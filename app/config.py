"""
TrainingProjectSpec and related configuration models for the Tinker Fine-Tuning Agent.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# Type aliases for configuration modes
Mode = Literal["cookbook_standard", "experimental_full_flex"]
TaskType = Literal["sft_chat"]  # MVP only supports supervised fine-tuning


class BaseModelConfig(BaseModel):
    """Configuration for the base model to fine-tune."""
    
    name: str = Field(
        ..., 
        description="Tinker base model name, e.g. meta-llama/Llama-3.1-8B"
    )
    lora_rank: int = Field(
        default=32,
        description="LoRA rank for fine-tuning"
    )
    max_seq_len: int = Field(
        default=32768,
        description="Maximum sequence length for training"
    )


class DatasetMappingSpec(BaseModel):
    """Mapping specification for converting row JSONL to conversation format."""
    
    format: Literal["row_jsonl"] = "row_jsonl"
    input_column: str = Field(
        ...,
        description="Column containing the user's question/input"
    )
    output_column: str = Field(
        ...,
        description="Column containing the ideal assistant output"
    )
    system_prompt: Optional[str] = Field(
        default="You are a helpful assistant.",
        description="System prompt to use for all conversations"
    )
    context_columns: List[str] = Field(
        default_factory=list,
        description="Columns to include as context"
    )
    metadata_columns: List[str] = Field(
        default_factory=list,
        description="Columns to preserve as metadata only"
    )
    context_mode: Literal["system", "user_prefix"] = Field(
        default="system",
        description="Where to inject context: in system prompt or as user message prefix"
    )
    include_raw_row_in_metadata: bool = Field(
        default=True,
        description="Whether to include the raw row in metadata"
    )


class DatasetConfig(BaseModel):
    """Configuration for the training dataset."""
    
    format: Literal["conversation_jsonl", "row_jsonl"] = Field(
        default="conversation_jsonl",
        description="Format of the uploaded dataset"
    )
    train_path: str = Field(
        ...,
        description="Path to the training data file"
    )
    val_path: Optional[str] = Field(
        default=None,
        description="Path to the validation data file"
    )
    mapping: Optional[Dict[str, Any]] = Field(
        default=None,
        description="DatasetMappingSpec for row_jsonl format"
    )
    description: Optional[str] = Field(
        default=None,
        description="Description of the dataset"
    )


class Hyperparams(BaseModel):
    """Hyperparameters for training."""
    
    num_epochs: int = Field(
        default=1,
        description="Number of training epochs"
    )
    learning_rate: float = Field(
        default=2e-4,
        description="Learning rate for optimizer"
    )
    lr_schedule: Literal["linear", "constant", "cosine"] = Field(
        default="linear",
        description="Learning rate schedule type"
    )
    batch_size: int = Field(
        default=128,
        description="Training batch size"
    )
    eval_every: int = Field(
        default=8,
        description="Run evaluation every N steps"
    )

    @field_validator("num_epochs")
    @classmethod
    def check_epochs(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("num_epochs must be > 0")
        return v

    @field_validator("learning_rate")
    @classmethod
    def check_learning_rate(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("learning_rate must be > 0")
        return v


class LoggingConfig(BaseModel):
    """Configuration for logging and output directories."""
    
    base_log_dir: str = Field(
        default="/workspace/logs",
        description="Base directory for all logs"
    )
    log_subdir: Optional[str] = Field(
        default=None,
        description="Subdirectory for this specific run"
    )


class EvalConfig(BaseModel):
    """Configuration for evaluation during training."""
    
    strategy: Literal["basic_metrics_only"] = Field(
        default="basic_metrics_only",
        description="Evaluation strategy to use"
    )


class TrainingProjectSpec(BaseModel):
    """
    Complete specification for a training project.
    This is the main configuration object that the wizard builds
    and the training runner consumes.
    """
    
    project_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this project"
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when the project was created"
    )

    name: str = Field(
        ...,
        description="Human-readable project name"
    )
    description: str = Field(
        ...,
        description="Description of the training project"
    )

    mode: Mode = Field(
        default="cookbook_standard",
        description="Training mode"
    )
    task_type: TaskType = Field(
        default="sft_chat",
        description="Type of training task"
    )

    base_model: BaseModelConfig = Field(
        ...,
        description="Base model configuration"
    )
    dataset: DatasetConfig = Field(
        ...,
        description="Dataset configuration"
    )
    hyperparams: Hyperparams = Field(
        default_factory=Hyperparams,
        description="Training hyperparameters"
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Logging configuration"
    )
    eval: EvalConfig = Field(
        default_factory=EvalConfig,
        description="Evaluation configuration"
    )

    def resolved_log_dir(self) -> str:
        """Get the full path to the log directory for this project."""
        subdir = self.logging.log_subdir or self.project_id
        return f"{self.logging.base_log_dir}/{subdir}"
