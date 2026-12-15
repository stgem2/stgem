"""Result files: JSON lines, one record per run (see the README for the fields)."""

import json
from pathlib import Path


def load_records(path) -> list:
    """The records of a JSON lines file; an empty list if it does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
