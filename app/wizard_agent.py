"""
Wizard agent powered by OpenRouter LLM for building TrainingProjectSpec.

Uses function calling to search Tinker documentation when needed.
"""
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from .agent_tools import AVAILABLE_TOOLS, handle_tool_call


# Initialize OpenRouter client
def get_client() -> OpenAI:
    """Get configured OpenAI client for OpenRouter."""
    return OpenAI(
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
    )


# Default model from environment
WIZARD_MODEL = os.getenv("OPENROUTER_WIZARD_MODEL", "x-ai/grok-4.1-fast")

# Path to system prompt
PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_system_prompt() -> str:
    """Load the wizard system prompt from file."""
    prompt_path = PROMPTS_DIR / "wizard_system.txt"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8")
    
    # Fallback basic prompt if file not found
    return """You are a configuration wizard for LLM fine-tuning.
Interview the user to build a TrainingProjectSpec JSON.
Return JSON with keys: assistant_message, updated_spec, done, missing_fields."""


def call_llm_with_tools(
    messages: List[Dict[str, Any]],
    max_tool_rounds: int = 3
) -> Dict[str, Any]:
    """
    Call the LLM with tool support, handling tool calls automatically.
    
    Args:
        messages: Conversation history
        max_tool_rounds: Maximum number of tool call rounds
        
    Returns:
        Final assistant message dict with role and content
    """
    client = get_client()
    current_messages = list(messages)
    
    for _ in range(max_tool_rounds):
        resp = client.chat.completions.create(
            model=WIZARD_MODEL,
            messages=current_messages,
            tools=AVAILABLE_TOOLS,
            tool_choice="auto",
            temperature=0.2,
        )
        msg = resp.choices[0].message

        # If no tool calls, return the final response
        if not getattr(msg, "tool_calls", None):
            return {"role": "assistant", "content": msg.content or ""}

        # Handle each tool call
        tool_messages: List[Dict[str, Any]] = []
        for tc in msg.tool_calls:
            tool_name = tc.function.name
            args_json = tc.function.arguments
            
            try:
                result = handle_tool_call(tool_name, args_json)
            except Exception as e:
                result = {"error": str(e)}
            
            tool_messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tool_name,
                "content": json.dumps(result),
            })

        # Add assistant's tool calls and tool responses to conversation
        current_messages.append({
            "role": "assistant",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                } for tc in msg.tool_calls
            ],
        })
        current_messages.extend(tool_messages)

    # If we exhausted tool rounds, make one final call without tools
    resp = client.chat.completions.create(
        model=WIZARD_MODEL,
        messages=current_messages,
        temperature=0.2,
    )
    return {"role": "assistant", "content": resp.choices[0].message.content or ""}


def wizard_step(
    user_message: str,
    history: List[Tuple[str, str]],
    current_spec: Optional[Dict[str, Any]] = None,
    file_info: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any], bool]:
    """
    Process one step of the wizard conversation.
    
    Args:
        user_message: The user's latest message
        history: List of (user_message, assistant_message) tuples
        current_spec: The current TrainingProjectSpec dict
        file_info: Optional info about uploaded file (columns, sample, etc.)
        
    Returns:
        Tuple of (assistant_message, updated_spec, done)
    """
    system_prompt = load_system_prompt()

    # Build message history
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})

    # Build current user message with context
    user_context = {
        "current_spec": current_spec or {},
        "user_message": user_message,
    }
    
    if file_info:
        user_context["file_info"] = file_info
        
    messages.append({
        "role": "user",
        "content": json.dumps(user_context, indent=2),
    })

    try:
        # Call LLM with tool support
        final_msg = call_llm_with_tools(messages)
        raw_content = final_msg.get("content", "")
        
        # Parse JSON response
        data = parse_wizard_response(raw_content)
        
        assistant_message = data.get("assistant_message", "I'm having trouble processing that. Could you rephrase?")
        updated_spec = data.get("updated_spec", current_spec or {})
        done = bool(data.get("done", False))
        
        return assistant_message, updated_spec, done
        
    except Exception as e:
        error_msg = f"Error communicating with wizard: {str(e)}"
        return error_msg, current_spec or {}, False


def parse_wizard_response(raw: str) -> Dict[str, Any]:
    """
    Parse the wizard's JSON response, handling potential formatting issues.
    
    Args:
        raw: Raw response string from the LLM
        
    Returns:
        Parsed JSON response dict
    """
    if not raw:
        return {
            "assistant_message": "I received no response. Please try again.",
            "updated_spec": {},
            "done": False,
            "missing_fields": []
        }
    
    # Try direct JSON parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    
    # Try to extract JSON from markdown code blocks
    if "```json" in raw:
        start = raw.find("```json") + 7
        end = raw.find("```", start)
        if end > start:
            try:
                return json.loads(raw[start:end].strip())
            except json.JSONDecodeError:
                pass
    
    if "```" in raw:
        start = raw.find("```") + 3
        end = raw.find("```", start)
        if end > start:
            try:
                return json.loads(raw[start:end].strip())
            except json.JSONDecodeError:
                pass
    
    # Try to find JSON object in the response
    brace_start = raw.find("{")
    brace_end = raw.rfind("}") + 1
    if brace_start >= 0 and brace_end > brace_start:
        try:
            return json.loads(raw[brace_start:brace_end])
        except json.JSONDecodeError:
            pass
    
    # Return a safe default with the raw text
    return {
        "assistant_message": raw[:1000] if len(raw) > 1000 else raw,
        "updated_spec": {},
        "done": False,
        "missing_fields": []
    }


def get_initial_greeting() -> str:
    """Get the initial greeting message for new conversations."""
    return """👋 Hello! I'm your fine-tuning wizard. I'll help you configure a training run for your LLM.

To get started, please tell me:
1. **What would you like to train your model to do?** (e.g., "Answer customer support questions", "Write code based on specifications")
2. **Do you have a dataset ready?** You can upload it using the file upload on the right.

What's your goal for this fine-tuning project?"""


def format_spec_for_display(spec: Dict[str, Any]) -> str:
    """Format the spec nicely for display in the UI."""
    if not spec:
        return "No configuration yet"
    return json.dumps(spec, indent=2)
