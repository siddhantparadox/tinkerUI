"""
Dataset preprocessing pipeline for transforming row JSONL to conversation format.
"""
import json
from typing import Any, Dict, Iterable, List, Optional


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    """
    Stream JSONL file line by line.
    
    Args:
        path: Path to the JSONL file
        
    Yields:
        Parsed JSON objects from each line
    """
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def row_to_conversation(
    row: Dict[str, Any], 
    mapping: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Convert a single row from row JSONL format to conversation format.
    
    Args:
        row: A single row from the JSONL file
        mapping: DatasetMappingSpec dictionary with column mappings
        
    Returns:
        Conversation object with messages and metadata
        
    Raises:
        ValueError: If required columns are missing or format is invalid
    """
    fmt = mapping.get("format", "row_jsonl")
    if fmt != "row_jsonl":
        raise ValueError(f"Unsupported format={fmt} in row_to_conversation")

    input_col = mapping.get("input_column")
    output_col = mapping.get("output_column")
    
    if not input_col or not output_col:
        raise ValueError("input_column and output_column are required in mapping")
    
    system_prompt = mapping.get("system_prompt") or "You are a helpful assistant."
    context_cols: List[str] = mapping.get("context_columns", [])
    metadata_cols: List[str] = mapping.get("metadata_columns", [])
    context_mode: str = mapping.get("context_mode", "system")
    include_raw = bool(mapping.get("include_raw_row_in_metadata", True))

    # Extract input and output text
    if input_col not in row:
        raise ValueError(f"Missing input column '{input_col}' in row: {list(row.keys())}")
    if output_col not in row:
        raise ValueError(f"Missing output column '{output_col}' in row: {list(row.keys())}")
    
    input_text = str(row.get(input_col, ""))
    output_text = str(row.get(output_col, ""))

    # Build context block from context columns
    context_lines = []
    for col in context_cols:
        val = row.get(col)
        if val is None:
            continue
        context_lines.append(f"{col}: {val}")
    context_block = "\n".join(context_lines)

    # Prepare message contents
    system_content = system_prompt
    user_content = input_text

    # Inject context based on mode
    if context_block:
        if context_mode == "system":
            system_content = system_prompt + "\n\nContext:\n" + context_block
        elif context_mode == "user_prefix":
            user_content = context_block + "\n\n" + input_text

    # Build messages list
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output_text},
    ]

    # Build metadata
    metadata: Dict[str, Any] = {}
    for col in metadata_cols:
        if col in row:
            metadata[col] = row[col]

    if include_raw:
        metadata["_raw"] = row

    return {"messages": messages, "metadata": metadata}


def validate_conversation_jsonl(path: str, max_check: int = 100) -> Dict[str, Any]:
    """
    Validate a conversation JSONL file.
    
    Args:
        path: Path to the JSONL file
        max_check: Maximum number of lines to validate
        
    Returns:
        Dict with validation results including line_count, valid, errors
    """
    errors = []
    line_count = 0
    
    try:
        for i, obj in enumerate(iter_jsonl(path)):
            line_count += 1
            if i >= max_check:
                break
                
            if "messages" not in obj:
                errors.append(f"Line {i+1}: Missing 'messages' field")
                continue
                
            messages = obj["messages"]
            if not isinstance(messages, list):
                errors.append(f"Line {i+1}: 'messages' must be a list")
                continue
                
            if len(messages) == 0:
                errors.append(f"Line {i+1}: 'messages' list is empty")
                continue
                
            for j, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    errors.append(f"Line {i+1}, message {j}: must be an object")
                    continue
                if "role" not in msg:
                    errors.append(f"Line {i+1}, message {j}: missing 'role'")
                if "content" not in msg:
                    errors.append(f"Line {i+1}, message {j}: missing 'content'")
                    
    except json.JSONDecodeError as e:
        errors.append(f"JSON parsing error: {e}")
    except Exception as e:
        errors.append(f"Error reading file: {e}")
        
    return {
        "line_count": line_count,
        "valid": len(errors) == 0,
        "errors": errors[:10],  # Limit error list
        "total_errors": len(errors)
    }


def convert_row_jsonl_to_conversations(
    raw_path: str,
    out_path: str,
    mapping: Dict[str, Any],
    max_examples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Convert a row JSONL file to conversation JSONL format.
    
    Args:
        raw_path: Path to the input row JSONL file
        out_path: Path for the output conversation JSONL file
        mapping: DatasetMappingSpec dictionary
        max_examples: Optional limit on number of examples to process
        
    Returns:
        Dict with count and any errors encountered
    """
    count = 0
    errors = []
    
    with open(out_path, "w", encoding="utf-8") as fout:
        for i, row in enumerate(iter_jsonl(raw_path)):
            try:
                conv = row_to_conversation(row, mapping)
                fout.write(json.dumps(conv, ensure_ascii=False) + "\n")
                count += 1
            except ValueError as e:
                errors.append(f"Row {i+1}: {e}")
                continue
                
            if max_examples is not None and count >= max_examples:
                break
                
    return {
        "converted_count": count,
        "error_count": len(errors),
        "errors": errors[:10],  # Limit error list
        "output_path": out_path
    }


def sample_jsonl(path: str, n: int = 5) -> List[Dict[str, Any]]:
    """
    Get a sample of rows from a JSONL file.
    
    Args:
        path: Path to the JSONL file
        n: Number of rows to sample
        
    Returns:
        List of sample rows
    """
    samples = []
    for i, row in enumerate(iter_jsonl(path)):
        if i >= n:
            break
        samples.append(row)
    return samples


def detect_columns(path: str, sample_size: int = 20) -> Dict[str, Any]:
    """
    Detect available columns in a JSONL file with heuristics for column roles.
    
    Args:
        path: Path to the JSONL file
        sample_size: Number of rows to sample for detection
        
    Returns:
        Dict with columns list and suggested mappings
    """
    all_keys = set()
    key_sample_values = {}
    
    for i, row in enumerate(iter_jsonl(path)):
        if i >= sample_size:
            break
        for key, value in row.items():
            all_keys.add(key)
            if key not in key_sample_values:
                key_sample_values[key] = []
            if len(key_sample_values[key]) < 3:
                key_sample_values[key].append(value)
    
    columns = sorted(list(all_keys))
    
    # Heuristics for column roles
    input_candidates = ["question", "prompt", "query", "input", "text", "instruction"]
    output_candidates = ["answer", "response", "completion", "output", "reply"]
    system_candidates = ["system", "system_prompt", "instruction"]
    
    suggested = {
        "input_column": None,
        "output_column": None,
        "system_prompt_column": None,
    }
    
    for col in columns:
        col_lower = col.lower()
        for candidate in input_candidates:
            if candidate in col_lower and suggested["input_column"] is None:
                suggested["input_column"] = col
                break
        for candidate in output_candidates:
            if candidate in col_lower and suggested["output_column"] is None:
                suggested["output_column"] = col
                break
        for candidate in system_candidates:
            if candidate in col_lower and suggested["system_prompt_column"] is None:
                suggested["system_prompt_column"] = col
                break
    
    return {
        "columns": columns,
        "sample_values": key_sample_values,
        "suggested_mapping": suggested,
        "is_conversation_format": "messages" in columns
    }
