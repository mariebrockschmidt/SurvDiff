ROOT_MARKER = "SurvDiff"
import os

# Find project root by walking up from this file
_curr = os.path.abspath(__file__)
_curr_dir = os.path.dirname(_curr)

while True:
    if os.path.basename(_curr_dir) == ROOT_MARKER:
        PROJECT_ROOT = _curr_dir
        break
    parent = os.path.dirname(_curr_dir)
    if parent == _curr_dir:
        raise RuntimeError(
            f"Could not find project root '{ROOT_MARKER}' starting from {_curr}"
        )
    _curr_dir = parent

# Exported constants (top-level, unconditional)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CKPT_DIR = os.path.join(PROJECT_ROOT, "benchmarks", "checkpoints")
META_DIR = os.path.join(PROJECT_ROOT, "benchmarks", "metadata")
EVAL_DIR = os.path.join(PROJECT_ROOT, "evaluation")

__all__ = ["PROJECT_ROOT", "DATA_DIR", "CKPT_DIR", "META_DIR", "EVAL_DIR"]