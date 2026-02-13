"""
Shared utility functions used across multiple scripts.
"""
import glob
import json
import os
from typing import Any, Dict, List, Optional, Tuple


def latest_glob(pattern: str) -> str:
    """Find the latest file matching a glob pattern."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match: {pattern}")
    return files[-1]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load a JSONL file into a list of dictionaries."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def parse_csv_env(name: str, default: str) -> List[str]:
    """Parse a comma-separated environment variable into a list of strings."""
    raw = os.environ.get(name, default)
    return [x.strip() for x in raw.split(",") if x.strip()]


def timestamp_from_runpath(run_path: str) -> str:
    """Extract timestamp from run path (e.g., runs/run_YYYYMMDD_HHMMSS.jsonl -> YYYYMMDD_HHMMSS)."""
    base = os.path.basename(run_path)
    return base.replace("run_", "").replace(".jsonl", "")


def ensure_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def to_float(x: Any) -> float:
    """Convert value to float, returning NaN on failure."""
    try:
        return float(x)
    except Exception:
        return float("nan")


def to_int(x: Any, default: int = 0) -> int:
    """Convert value to int, returning default on failure."""
    try:
        return int(x)
    except Exception:
        return default


def stderr(x: Any) -> float:
    """
    Compute standard error of the mean.
    
    Args:
        x: Array-like or list of numbers
        
    Returns:
        Standard error, or NaN if insufficient data
    """
    import numpy as np
    arr = np.asarray(x, dtype=np.float32)
    arr = arr[~np.isnan(arr)]
    if arr.size <= 1:
        return float("nan")
    return float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def is_all_nan_vec(x: Any) -> bool:
    """Check if all elements in a vector are NaN."""
    import numpy as np
    return bool(np.all(np.isnan(x)))

