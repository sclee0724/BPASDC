"""Atomic metadata writes complement the two-generation PyTorch checkpoints."""
import json
import os
from pathlib import Path


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    encoded = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    with temporary.open('w', encoding='utf-8') as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
