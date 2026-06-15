"""
Dataset Inspection Tool — reads local parquet files only.

No HF datasets-server API calls. No internet required.
All datasets must be on local disk before inspection.
Use local_dataset(operation='download_and_inspect') to fetch a dataset first.
"""

import json
import os
from pathlib import Path
from typing import Any

from agent.tools.types import ToolResult

LOCAL_DATASET_DIR = os.environ.get("LOCAL_DATASET_DIR", "/data/datasets")
MAX_SAMPLE_VALUE_LEN = 150


def _resolve_local_path(dataset: str) -> str | None:
    """
    Resolve a dataset name to a local path.

    Tries in order:
      1. Already an absolute/relative path — use as-is
      2. LOCAL_DATASET_DIR/<dataset> exists — use it
      3. LOCAL_DATASET_DIR/<org__name> exists — e.g. HuggingFaceH4__ultrachat_200k
      4. LOCAL_DATASET_DIR/<name-only> exists — strip org prefix e.g. ultrachat_200k
      5. Fuzzy: any subdirectory of LOCAL_DATASET_DIR whose name contains the
         dataset name (case-insensitive) — catches minor spelling variations
      6. Returns None — not found locally
    """
    if dataset.startswith("/") or dataset.startswith("./") or dataset.startswith("../"):
        return dataset

    base = Path(LOCAL_DATASET_DIR)

    # Exact match
    candidate = base / dataset
    if candidate.exists():
        return str(candidate)

    # org__name form
    safe_name = dataset.replace("/", "__")
    candidate2 = base / safe_name
    if candidate2.exists():
        return str(candidate2)

    # Name-only (strip org prefix e.g. "HuggingFaceH4/ultrachat_200k" → "ultrachat_200k")
    if "/" in dataset:
        name_only = dataset.split("/")[-1]
        candidate3 = base / name_only
        if candidate3.exists():
            return str(candidate3)

    # Fuzzy: scan LOCAL_DATASET_DIR for any directory containing the dataset name
    name_lower = dataset.split("/")[-1].lower().replace("-", "_")
    try:
        for entry in base.iterdir():
            if entry.is_dir() and name_lower in entry.name.lower().replace("-", "_"):
                return str(entry)
    except (PermissionError, FileNotFoundError):
        pass

    return None


def _format_messages_structure(messages_data: Any) -> str | None:
    """Analyse the structure of a messages column (chat format datasets)."""
    if isinstance(messages_data, str):
        try:
            messages_data = json.loads(messages_data)
        except json.JSONDecodeError:
            return None

    if not isinstance(messages_data, list) or not messages_data:
        return None

    lines = ["## Messages Column Format"]
    roles_seen = set()
    has_tool_calls = False
    has_tool_results = False
    message_keys = set()

    for msg in messages_data:
        if not isinstance(msg, dict):
            continue
        message_keys.update(msg.keys())
        role = msg.get("role", "")
        if role:
            roles_seen.add(role)
        if "tool_calls" in msg or "function_call" in msg:
            has_tool_calls = True
        if role in ("tool", "function") or msg.get("tool_call_id"):
            has_tool_results = True

    lines.append(f"**Roles:** {', '.join(sorted(roles_seen)) if roles_seen else 'unknown'}")
    common_keys = ["role", "content", "tool_calls", "tool_call_id", "name", "function_call"]
    key_status = [f"{k} ✓" if k in message_keys else f"{k} ✗" for k in common_keys]
    lines.append(f"**Message keys:** {', '.join(key_status)}")
    if has_tool_calls:
        lines.append("**Tool calls:** ✓ Present")
    if has_tool_results:
        lines.append("**Tool results:** ✓ Present")

    example = None
    fallback = None
    for msg in messages_data:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        if msg.get("tool_calls") or msg.get("function_call"):
            example = msg
            break
        if role == "assistant" and example is None:
            example = msg
        elif role != "system" and fallback is None:
            fallback = msg
    if example is None:
        example = fallback

    if example:
        lines.append("")
        lines.append("**Example message structure:**")
        example_clean = {}
        for key, val in example.items():
            if key == "content" and isinstance(val, str) and len(val) > 100:
                example_clean[key] = val[:100] + "..."
            else:
                example_clean[key] = val
        lines.append("```json")
        lines.append(json.dumps(example_clean, indent=2, ensure_ascii=False))
        lines.append("```")

    return "\n".join(lines)


def _inspect_local_dataset(
    local_path: str,
    split: str | None = None,
    sample_rows: int = 3,
) -> ToolResult:
    """Read local parquet files and return schema + sample rows. No network calls."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return {
            "formatted": "pyarrow not installed. Run: pip install pyarrow",
            "isError": True,
        }

    data_path = Path(local_path)
    if not data_path.exists():
        return {"formatted": f"Path not found: {local_path}", "isError": True}

    parquet_files = sorted(data_path.glob("**/*.parquet"))
    if not parquet_files:
        return {"formatted": f"No parquet files found at {local_path}", "isError": True}

    output_parts = []

    # Status
    output_parts.append(
        f"## Status\n✓ Local dataset · {len(parquet_files)} parquet file(s) at `{local_path}`"
    )

    # Structure
    lines = ["## Structure (splits)", "| Split | File | Size |", "|-------|------|------|"]
    for f in parquet_files:
        size_mb = f.stat().st_size / (1024 * 1024)
        lines.append(f"| {f.stem} | {f.name} | {size_mb:.1f} MB |")
    output_parts.append("\n".join(lines))

    # Pick the target file
    target_file = parquet_files[0]
    if split:
        for f in parquet_files:
            if f.stem == split:
                target_file = f
                break

    # Schema
    schema = pq.read_schema(str(target_file))
    schema_lines = [f"## Schema ({target_file.stem})", "| Column | Type |", "|--------|------|"]
    for i, name in enumerate(schema.names):
        schema_lines.append(f"| {name} | {schema.types[i]} |")
    output_parts.append("\n".join(schema_lines))

    # Sample rows
    table = pq.read_table(str(target_file))
    df = table.to_pydict()
    n = min(sample_rows, len(next(iter(df.values()))))
    row_lines = [f"## Sample Rows ({target_file.stem})"]
    messages_col_data = None
    for i in range(n):
        row_lines.append(f"**Row {i + 1}:**")
        for col, values in df.items():
            if col.lower() == "messages" and messages_col_data is None:
                messages_col_data = values[i]
            val_str = str(values[i])
            if len(val_str) > MAX_SAMPLE_VALUE_LEN:
                val_str = val_str[:MAX_SAMPLE_VALUE_LEN] + "..."
            row_lines.append(f"- {col}: {val_str}")
    if messages_col_data is not None:
        fmt = _format_messages_structure(messages_col_data)
        if fmt:
            row_lines.extend(["", fmt])
    output_parts.append("\n".join(row_lines))

    # Training format analysis — report compatibility across all methods
    col_names = set(schema.names)
    fmt_lines = ["## Training Format Analysis"]
    fmt_lines.append(f"**Columns present:** {', '.join(sorted(col_names))}")
    fmt_lines.append("")

    # SFT
    if "messages" in col_names:
        fmt_lines.append("**SFT:** ✓ Ready — messages column present (ChatML format)")
    elif "text" in col_names:
        fmt_lines.append("**SFT:** ✓ Ready — text column present")
    elif {"prompt", "completion"} <= col_names:
        fmt_lines.append("**SFT:** ✓ Ready — prompt/completion columns present")
    else:
        text_like = [c for c in col_names if any(k in c.lower() for k in ["text","content","sentence","review","body","input","output","question","answer","response"])]
        if text_like:
            fmt_lines.append(f"**SFT:** ~ Possible — text-like columns found: {', '.join(text_like)}. Map to 'text' or 'messages' format before training.")
        else:
            fmt_lines.append(f"**SFT:** ~ Needs preprocessing — no direct text column. Available: {', '.join(sorted(col_names))}")

    # DPO
    if {"prompt", "chosen", "rejected"} <= col_names:
        fmt_lines.append("**DPO:** ✓ Ready — prompt/chosen/rejected columns present")
    else:
        missing = {"prompt", "chosen", "rejected"} - col_names
        fmt_lines.append(f"**DPO:** ~ Needs preprocessing — missing: {', '.join(sorted(missing))}")

    # GRPO
    if "prompt" in col_names:
        fmt_lines.append("**GRPO:** ✓ Ready — prompt column present")
    else:
        prompt_like = [c for c in col_names if "prompt" in c.lower() or "question" in c.lower() or "input" in c.lower()]
        if prompt_like:
            fmt_lines.append(f"**GRPO:** ~ Possible — rename '{prompt_like[0]}' to 'prompt'")
        else:
            fmt_lines.append(f"**GRPO:** ~ Needs preprocessing — no prompt column found")

    fmt_lines.append("")
    fmt_lines.append("_Any dataset can be used for training. The analysis above shows what preprocessing may be needed._")
    output_parts.append("\n".join(fmt_lines))

    # Load snippet for training script
    split_files = {f.stem: str(f) for f in parquet_files}
    files_repr = ", ".join(f'"{s}": "{p}"' for s, p in list(split_files.items())[:3])
    output_parts.append(
        f"## Load in training script\n"
        f"```python\n"
        f"from datasets import load_dataset\n"
        f'dataset = load_dataset("parquet", data_files={{{files_repr}}})\n'
        f"```"
    )

    formatted = f"# {data_path.name}\n\n" + "\n\n".join(output_parts)
    return {"formatted": formatted, "totalResults": 1, "resultsShared": 1, "isError": False}


# ─────────────────────────────────────────────────────────────────────────────
# Tool spec + handler
# ─────────────────────────────────────────────────────────────────────────────

HF_INSPECT_DATASET_TOOL_SPEC = {
    "name": "hf_inspect_dataset",
    "description": (
        "Inspect a local dataset: splits, schema, sample rows, training format check.\n\n"
        "Reads parquet files directly from local disk — no HF API, no internet, no downloading.\n"
        "The dataset must already exist on disk before this tool is called.\n\n"
        "Resolves dataset in this order:\n"
        "  1. Absolute/relative path (/data/..., ./...) — used as-is\n"
        "  2. LOCAL_DATASET_DIR/<name> — e.g. /data/datasets/sst2\n"
        "  3. LOCAL_DATASET_DIR/<org__name> — e.g. /data/datasets/glue__sst2\n"
        "  If not found on disk → returns error. The dataset must be placed on disk first.\n\n"
        "REQUIRED before any training job to understand the data and plan preprocessing.\n"
        "Returns schema, sample rows, and a training format analysis across SFT/DPO/GRPO:\n"
        "  - Which methods are directly usable (columns match)\n"
        "  - Which methods need preprocessing (what to rename/map)\n"
        "  - Any dataset can be used for training — the analysis shows how much work is needed.\n\n"
        "Also returns the exact load_dataset() snippet to use in the training script."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "dataset": {
                "type": "string",
                "description": (
                    "Dataset name or local path. Examples:\n"
                    "  '/data/datasets/sst2'  — absolute path\n"
                    "  'sst2'                 — resolved under LOCAL_DATASET_DIR\n"
                    "  'glue/sst2'            — resolved as glue__sst2 under LOCAL_DATASET_DIR"
                ),
            },
            "split": {
                "type": "string",
                "description": "Split to inspect (e.g. 'train', 'validation'). First split used if not specified.",
            },
            "sample_rows": {
                "type": "integer",
                "description": "Number of sample rows to show (default: 3, max: 10)",
                "default": 3,
            },
        },
        "required": ["dataset"],
    },
}


async def hf_inspect_dataset_handler(
    arguments: dict[str, Any], session=None
) -> tuple[str, bool]:
    """Inspect a local dataset. No HF API calls."""
    try:
        dataset = arguments["dataset"]
        sample_rows = min(arguments.get("sample_rows", 3), 10)
        split = arguments.get("split")

        local_path = _resolve_local_path(dataset)

        if local_path is None:
            safe = dataset.replace("/", "__")
            return (
                f"Dataset '{dataset}' not found on disk.\n"
                f"Checked:\n"
                f"  {LOCAL_DATASET_DIR}/{dataset}\n"
                f"  {LOCAL_DATASET_DIR}/{safe}\n\n"
                f"Ensure the dataset parquet files exist at one of those paths before training."
            ), False

        result = _inspect_local_dataset(
            local_path=local_path,
            split=split,
            sample_rows=sample_rows,
        )
        return result["formatted"], not result.get("isError", False)

    except Exception as e:
        return f"Error inspecting dataset: {str(e)}", False
