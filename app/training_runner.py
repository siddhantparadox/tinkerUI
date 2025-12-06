"""
Training runner that integrates with Tinker Cookbook for supervised fine-tuning.
"""
import argparse
import asyncio
import json
import os
from typing import Any

# Tinker Cookbook imports (these will be available in the Docker container)
try:
    from tinker_cookbook import cli_utils, model_info
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised import train
    from tinker_cookbook.supervised.data import FromConversationFileBuilder
    from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
    TINKER_AVAILABLE = True
except ImportError:
    TINKER_AVAILABLE = False
    print("Warning: Tinker Cookbook not available. Training will not work.")

from .config import TrainingProjectSpec
from .preprocess import convert_row_jsonl_to_conversations


def build_dataset(spec: TrainingProjectSpec):
    """
    Build a dataset object from the training project spec.
    
    Args:
        spec: TrainingProjectSpec with dataset configuration
        
    Returns:
        FromConversationFileBuilder instance
    """
    if not TINKER_AVAILABLE:
        raise RuntimeError("Tinker Cookbook is not installed")
    
    model_name = spec.base_model.name
    renderer_name = model_info.get_recommended_renderer_name(model_name)

    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=model_name,
        renderer_name=renderer_name,
        max_length=spec.base_model.max_seq_len,
        batch_size=spec.hyperparams.batch_size,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )

    dataset_cfg = spec.dataset
    file_path = dataset_cfg.train_path

    # If row_jsonl format, transform to conversations first
    if dataset_cfg.format == "row_jsonl":
        mapping = dataset_cfg.mapping or {}
        out_path = os.path.join(
            os.path.dirname(file_path),
            "train_conversations.jsonl",
        )
        result = convert_row_jsonl_to_conversations(
            raw_path=file_path,
            out_path=out_path,
            mapping=mapping,
        )
        print(f"Converted {result['converted_count']} rows to conversation format")
        if result['error_count'] > 0:
            print(f"Warning: {result['error_count']} rows had errors")
        file_path = out_path

    # Create dataset builder
    return FromConversationFileBuilder(
        common_config=common_config,
        file_path=file_path,
    )


def build_train_config(spec: TrainingProjectSpec):
    """
    Build a training configuration from the project spec.
    
    Args:
        spec: TrainingProjectSpec with all configurations
        
    Returns:
        train.Config instance
    """
    if not TINKER_AVAILABLE:
        raise RuntimeError("Tinker Cookbook is not installed")
    
    dataset_builder = build_dataset(spec)
    model_name = spec.base_model.name

    log_dir = spec.resolved_log_dir()
    os.makedirs(log_dir, exist_ok=True)

    config = train.Config(
        log_path=log_dir,
        model_name=model_name,
        dataset_builder=dataset_builder,
        learning_rate=spec.hyperparams.learning_rate,
        lr_schedule=spec.hyperparams.lr_schedule,
        num_epochs=spec.hyperparams.num_epochs,
        eval_every=spec.hyperparams.eval_every,
    )
    return config


async def _run(spec_path: str) -> None:
    """
    Run training from a spec file path.
    
    Args:
        spec_path: Path to TrainingProjectSpec JSON file
    """
    if not TINKER_AVAILABLE:
        raise RuntimeError("Tinker Cookbook is not installed")
    
    print(f"Loading spec from: {spec_path}")
    with open(spec_path) as f:
        spec_dict: dict[str, Any] = json.load(f)
    
    spec = TrainingProjectSpec.model_validate(spec_dict)
    print(f"Project: {spec.name}")
    print(f"Model: {spec.base_model.name}")
    print(f"Dataset: {spec.dataset.train_path}")

    config = build_train_config(spec)

    # Note: We don't call cli_utils.check_log_dir() since we manage log directories
    # ourselves in jobs.py and the subprocess doesn't have an interactive TTY

    print("Starting training...")
    await train.main(config)
    print("Training complete!")


def main():
    """CLI entrypoint for running training."""
    parser = argparse.ArgumentParser(
        description="Run Tinker fine-tuning from a TrainingProjectSpec"
    )
    parser.add_argument(
        "--spec",
        required=True,
        help="Path to TrainingProjectSpec JSON file"
    )
    args = parser.parse_args()
    
    asyncio.run(_run(args.spec))


if __name__ == "__main__":
    main()
