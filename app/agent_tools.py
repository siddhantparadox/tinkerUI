"""
Tool definitions and handlers for the LLM agent.

Exposes functions as OpenAI-compatible tools for function calling.
"""
import json
from typing import Any, Dict, List

from .docstore import search_tinker_docs


# Tool specification for the search_tinker_docs function
DOC_TOOL_SPEC: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_tinker_docs",
        "description": (
            "Search the local Tinker + Tinker Cookbook documentation. "
            "Use this when you need exact details about Tinker APIs, training loops, "
            "cookbook recipes, dataset formats, model configurations, or code examples. "
            "Returns the most relevant documentation chunks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query describing what you're looking for",
                },
                "top_k": {
                    "type": "integer",
                    "description": "How many documentation chunks to return (1-10)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}


# List of all available tools
AVAILABLE_TOOLS: List[Dict[str, Any]] = [DOC_TOOL_SPEC]


def handle_tool_call(name: str, arguments_json: str) -> Dict[str, Any]:
    """
    Execute the requested tool and return the result.
    
    Args:
        name: Name of the tool to execute
        arguments_json: JSON string of tool arguments
        
    Returns:
        Tool execution result as a dict
        
    Raises:
        ValueError: If tool name is unknown
    """
    try:
        args = json.loads(arguments_json or "{}")
    except json.JSONDecodeError:
        return {"error": f"Invalid JSON arguments: {arguments_json}"}

    if name == "search_tinker_docs":
        query = args.get("query", "")
        top_k = int(args.get("top_k", 5))
        
        # Clamp top_k to valid range
        top_k = max(1, min(10, top_k))
        
        results = search_tinker_docs(query, top_k=top_k)
        return {"results": results}

    raise ValueError(f"Unknown tool name: {name}")


def format_tool_results_for_context(results: List[Dict[str, Any]]) -> str:
    """
    Format search results into a readable context string.
    
    Args:
        results: List of search result dicts
        
    Returns:
        Formatted string for LLM context
    """
    if not results:
        return "No relevant documentation found."
    
    lines = ["## Relevant Documentation:\n"]
    for i, result in enumerate(results, 1):
        score = result.get("score", 0)
        text = result.get("text", "")
        lines.append(f"### Result {i} (relevance: {score:.2f})\n{text}\n")
    
    return "\n".join(lines)
