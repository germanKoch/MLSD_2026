"""Read and write local incident snapshots and reports."""

import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[2] / "runs" / "incident_diagnosis"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def report_path(run: str) -> Path:
    return WORK / f"{run}.json"
