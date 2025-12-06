"""
Gradio UI for the Tinker Fine-Tuning Agent.
"""
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd

from .config import TrainingProjectSpec
from .docstore import init_docstore, is_initialized as docstore_initialized
from .jobs import (
    delete_job,
    format_jobs_for_display,
    get_job_logs,
    refresh_status,
    start_job,
    stop_job,
)
from .preprocess import detect_columns, sample_jsonl, validate_conversation_jsonl
from .wizard_agent import (
    format_spec_for_display,
    get_initial_greeting,
    wizard_step,
)


# Data upload directory - create it if it doesn't exist
UPLOAD_DIR = "/data/uploads" if os.path.exists("/data") or os.access("/", os.W_OK) else "./data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Docstore initialization status
_DOCSTORE_STATUS: Dict[str, Any] = {"initialized": False}


def initialize_docstore() -> Dict[str, Any]:
    """Initialize the docstore with Tinker documentation."""
    global _DOCSTORE_STATUS
    
    # Try multiple possible paths for the docs
    possible_paths = [
        Path(__file__).resolve().parent.parent / "docs" / "tinker_all.md",
        Path("/workspace/docs/tinker_all.md"),
        Path("./docs/tinker_all.md"),
    ]
    
    for docs_path in possible_paths:
        if docs_path.exists():
            result = init_docstore(str(docs_path))
            _DOCSTORE_STATUS = result
            if result.get("success"):
                print(f"✅ Docstore initialized: {result['num_chunks']} chunks from {docs_path}")
            return result
    
    _DOCSTORE_STATUS = {
        "success": False,
        "initialized": False,
        "error": "tinker_all.md not found in docs/ directory"
    }
    print("⚠️ Docstore not initialized: tinker_all.md not found")
    return _DOCSTORE_STATUS


def handle_file_upload(file) -> Tuple[str, Dict[str, Any]]:
    """
    Handle file upload and analyze the dataset.
    
    Returns:
        Tuple of (status message, file_info dict)
    """
    if file is None:
        return "No file uploaded", {}
    
    # Generate unique project ID for this upload
    project_id = str(uuid.uuid4())
    project_dir = os.path.join(UPLOAD_DIR, project_id)
    os.makedirs(project_dir, exist_ok=True)
    
    # Copy file to project directory
    dest_path = os.path.join(project_dir, "train_raw.jsonl")
    shutil.copy(file.name, dest_path)
    
    # Analyze the file
    columns_info = detect_columns(dest_path)
    samples = sample_jsonl(dest_path, n=3)
    
    file_info = {
        "project_id": project_id,
        "file_path": dest_path,
        "columns": columns_info["columns"],
        "suggested_mapping": columns_info["suggested_mapping"],
        "is_conversation_format": columns_info["is_conversation_format"],
        "sample_rows": samples,
    }
    
    # Validate if it looks like conversation format
    if columns_info["is_conversation_format"]:
        validation = validate_conversation_jsonl(dest_path)
        file_info["validation"] = validation
    
    status = f"✅ File uploaded successfully!\n"
    status += f"📁 Project ID: {project_id[:8]}...\n"
    status += f"📊 Detected {len(columns_info['columns'])} columns: {', '.join(columns_info['columns'][:10])}"
    if len(columns_info['columns']) > 10:
        status += f" (and {len(columns_info['columns']) - 10} more)"
    
    if columns_info["is_conversation_format"]:
        status += "\n\n✨ This looks like a conversation-format dataset!"
    else:
        status += "\n\n📝 This is a row-format dataset. The wizard will help you map columns."
        if columns_info["suggested_mapping"]["input_column"]:
            status += f"\n   Suggested input column: {columns_info['suggested_mapping']['input_column']}"
        if columns_info["suggested_mapping"]["output_column"]:
            status += f"\n   Suggested output column: {columns_info['suggested_mapping']['output_column']}"
    
    return status, file_info


def chat_with_wizard(
    message: str,
    history: List[Dict[str, str]],
    spec_state: Dict[str, Any],
    file_info_state: Dict[str, Any],
) -> Tuple[List[Dict[str, str]], Dict[str, Any], str]:
    """
    Handle chat interaction with the wizard.
    
    Returns:
        Tuple of (updated history, updated spec, spec display)
    """
    if not message.strip():
        return history, spec_state, format_spec_for_display(spec_state)
    
    # Convert gradio history format to our format
    history_tuples = []
    for i in range(0, len(history) - 1, 2):
        if i + 1 < len(history):
            user_msg = history[i].get("content", "") if isinstance(history[i], dict) else str(history[i])
            asst_msg = history[i + 1].get("content", "") if isinstance(history[i + 1], dict) else str(history[i + 1])
            history_tuples.append((user_msg, asst_msg))
    
    # Inject file info into spec if we have it
    if file_info_state and "file_path" in file_info_state:
        if "dataset" not in spec_state:
            spec_state["dataset"] = {}
        spec_state["dataset"]["train_path"] = file_info_state["file_path"]
        
        if file_info_state.get("is_conversation_format"):
            spec_state["dataset"]["format"] = "conversation_jsonl"
        else:
            spec_state["dataset"]["format"] = "row_jsonl"
    
    # Call wizard
    assistant_msg, updated_spec, done = wizard_step(
        user_message=message,
        history=history_tuples,
        current_spec=spec_state,
        file_info=file_info_state if file_info_state else None,
    )
    
    # Update history
    new_history = list(history)
    new_history.append({"role": "user", "content": message})
    new_history.append({"role": "assistant", "content": assistant_msg})
    
    return new_history, updated_spec, format_spec_for_display(updated_spec)


def launch_training(spec_state: Dict[str, Any]) -> str:
    """
    Launch a training job from the current spec.
    
    Returns:
        Status message
    """
    if not spec_state:
        return "❌ No training configuration available. Please chat with the wizard first."
    
    # Validate required fields
    required_fields = ["name", "description", "base_model", "dataset"]
    missing = []
    for field in required_fields:
        if field not in spec_state or not spec_state[field]:
            missing.append(field)
    
    if "base_model" in spec_state and "name" not in spec_state.get("base_model", {}):
        missing.append("base_model.name")
    
    if "dataset" in spec_state and "train_path" not in spec_state.get("dataset", {}):
        missing.append("dataset.train_path")
    
    if missing:
        return f"❌ Missing required fields: {', '.join(missing)}\n\nPlease continue chatting with the wizard to complete the configuration."
    
    try:
        # Create TrainingProjectSpec
        spec = TrainingProjectSpec.model_validate(spec_state)
        
        # Start the job
        job = start_job(spec)
        
        if job.status == "RUNNING":
            return f"🚀 Training job started!\n\nJob ID: {job.job_id}\nLog directory: {job.log_dir}\n\nCheck the Jobs tab for status updates."
        else:
            return f"❌ Failed to start training: {job.error_message}"
            
    except Exception as e:
        return f"❌ Error starting training: {str(e)}"


def refresh_jobs_table() -> pd.DataFrame:
    """Refresh and return the jobs table."""
    jobs = format_jobs_for_display()
    if not jobs:
        return pd.DataFrame(columns=["ID", "Name", "Model", "Status", "Started", "Duration"])
    return pd.DataFrame(jobs)


def get_logs_for_job(job_id: str, log_type: str) -> str:
    """Get logs for a specific job."""
    if not job_id:
        return "Select a job to view logs"
    
    # Extract full job ID from abbreviated display
    jobs = refresh_status()
    for full_id in jobs.keys():
        if full_id.startswith(job_id.replace("...", "")):
            return get_job_logs(full_id, log_type)
    
    return "Job not found"


def create_ui() -> gr.Blocks:
    """Create the Gradio UI."""
    
    with gr.Blocks() as app:
        
        # State variables
        spec_state = gr.State({})
        file_info_state = gr.State({})
        
        gr.Markdown(
            """
            # 🔧 Tinker Fine-Tuning Agent
            
            Configure and launch LLM fine-tuning jobs through a conversational interface.
            """
        )
        
        with gr.Tabs():
            # Tab 1: Wizard & Dataset
            with gr.TabItem("🧙 Wizard & Dataset"):
                with gr.Row():
                    # Left column: Chat
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            value=[{"role": "assistant", "content": get_initial_greeting()}],
                            height=500,
                            show_label=False,
                        )
                        
                        with gr.Row():
                            msg_input = gr.Textbox(
                                placeholder="Type your message here...",
                                show_label=False,
                                scale=5,
                            )
                            send_btn = gr.Button("Send", variant="primary", scale=1)
                    
                    # Right column: Upload & Controls
                    with gr.Column(scale=2):
                        gr.Markdown("### 📁 Dataset Upload")
                        file_upload = gr.File(
                            label="Upload JSONL Dataset",
                            file_types=[".jsonl", ".json"],
                        )
                        upload_status = gr.Textbox(
                            label="Upload Status",
                            lines=6,
                            interactive=False,
                        )
                        
                        gr.Markdown("### 📋 Current Configuration")
                        spec_display = gr.Code(
                            label="Training Spec (JSON)",
                            language="json",
                            lines=12,
                        )
                        
                        gr.Markdown("### 🚀 Launch Training")
                        train_btn = gr.Button(
                            "Start Training",
                            variant="primary",
                            size="lg",
                        )
                        train_status = gr.Markdown("")
                
                # Event handlers for wizard tab
                def on_upload(file):
                    status, file_info = handle_file_upload(file)
                    return status, file_info
                
                file_upload.change(
                    fn=on_upload,
                    inputs=[file_upload],
                    outputs=[upload_status, file_info_state],
                )
                
                def on_send(message, history, spec, file_info):
                    new_history, new_spec, spec_text = chat_with_wizard(
                        message, history, spec, file_info
                    )
                    return new_history, new_spec, spec_text, ""
                
                send_btn.click(
                    fn=on_send,
                    inputs=[msg_input, chatbot, spec_state, file_info_state],
                    outputs=[chatbot, spec_state, spec_display, msg_input],
                )
                
                msg_input.submit(
                    fn=on_send,
                    inputs=[msg_input, chatbot, spec_state, file_info_state],
                    outputs=[chatbot, spec_state, spec_display, msg_input],
                )
                
                train_btn.click(
                    fn=launch_training,
                    inputs=[spec_state],
                    outputs=[train_status],
                )
            
            # Tab 2: Jobs
            with gr.TabItem("📊 Jobs"):
                gr.Markdown("### Training Jobs")
                
                with gr.Row():
                    refresh_btn = gr.Button("🔄 Refresh", variant="secondary")
                
                jobs_table = gr.Dataframe(
                    headers=["ID", "Name", "Model", "Status", "Started", "Duration"],
                    datatype=["str", "str", "str", "str", "str", "str"],
                    interactive=False,
                )
                
                gr.Markdown("### Job Actions")
                with gr.Row():
                    job_selector = gr.Dropdown(
                        label="Select Job",
                        choices=[],
                        interactive=True,
                    )
                    
                with gr.Row():
                    view_stdout_btn = gr.Button("📄 View stdout")
                    view_stderr_btn = gr.Button("📄 View stderr")
                    delete_job_btn = gr.Button("🗑️ Delete Job", variant="stop")
                
                action_status = gr.Markdown("")
                
                logs_display = gr.Code(
                    label="Job Logs",
                    language="shell",
                    lines=20,
                )
                
                # Helper to get job choices
                def get_job_choices():
                    jobs = format_jobs_for_display()
                    return [f"{j['ID']} - {j['Name']} ({j['Status']})" for j in jobs]
                
                def extract_job_id(selection: str) -> str:
                    if not selection:
                        return ""
                    return selection.split(" - ")[0].strip()
                
                # Event handlers for jobs tab
                def refresh_all():
                    table = refresh_jobs_table()
                    choices = get_job_choices()
                    return table, gr.update(choices=choices, value=None)
                
                refresh_btn.click(
                    fn=refresh_all,
                    inputs=[],
                    outputs=[jobs_table, job_selector],
                )
                
                def view_logs(selection: str, log_type: str):
                    job_id = extract_job_id(selection)
                    if not job_id:
                        return "❌ Please select a job first"
                    return get_logs_for_job(job_id, log_type)
                
                view_stdout_btn.click(
                    fn=lambda s: view_logs(s, "stdout"),
                    inputs=[job_selector],
                    outputs=[logs_display],
                )
                
                view_stderr_btn.click(
                    fn=lambda s: view_logs(s, "stderr"),
                    inputs=[job_selector],
                    outputs=[logs_display],
                )
                
                def handle_delete_job(selection: str):
                    job_id = extract_job_id(selection)
                    if not job_id:
                        return "❌ Please select a job first", refresh_jobs_table(), gr.update(choices=get_job_choices(), value=None)
                    if delete_job(job_id):
                        return f"✅ Job deleted (including all data)", refresh_jobs_table(), gr.update(choices=get_job_choices(), value=None)
                    return f"❌ Failed to delete job", refresh_jobs_table(), gr.update(choices=get_job_choices(), value=None)
                
                delete_job_btn.click(
                    fn=handle_delete_job,
                    inputs=[job_selector],
                    outputs=[action_status, jobs_table, job_selector],
                )
                
                # Auto-refresh on load
                def init_jobs():
                    table = refresh_jobs_table()
                    choices = get_job_choices()
                    return table, gr.update(choices=choices)
                
                # Auto-refresh on tab load
                app.load(
                    fn=init_jobs,
                    inputs=[],
                    outputs=[jobs_table, job_selector],
                )
        
        gr.Markdown(
            """
            ---
            *Powered by [Tinker](https://thinkingmachines.ai/tinker) & [OpenRouter](https://openrouter.ai)*
            """
        )
    
    return app


def main():
    """Main entry point."""
    # Initialize docstore for Tinker documentation search
    print("🔄 Initializing Tinker documentation store...")
    initialize_docstore()
    
    # Create and launch the UI
    app = create_ui()
    app.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        app_kwargs={
            "title": "Tinker Fine-Tuning Agent",
        },
    )


if __name__ == "__main__":
    main()
