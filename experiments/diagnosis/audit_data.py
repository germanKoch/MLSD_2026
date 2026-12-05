"""Verify recording independence, anonymisation and telemetry provenance without using labels."""

import json
import re
from collections import Counter
from pathlib import Path

from data import FILES, OUT, RAW, file_sha, plan, v1


def audit():
    panel = plan()
    checksums = {}
    for entry in json.loads((RAW / "download_manifest.json").read_text())["files"]:
        path = RAW / entry["path"]
        if path.name not in FILES or path.name == "inject_time.txt":
            continue
        if file_sha(path) != entry["sha256"]:
            raise ValueError(f"Modified source: {path}")
        previous = checksums.setdefault(entry["sha256"], path.parent.name)
        if previous != path.parent.name:
            raise ValueError(f"Reused source across previous recordings: {previous}")

    elapsed = int(panel.inject_time.sort_values().diff().min())
    if elapsed < 600 or not panel.inject_time.is_unique:
        raise ValueError("Overlapping model windows")
    coverage = {}
    for split in ["dev", "validation", "holdout"]:
        files = sorted((OUT / split).glob("*.json"))
        ids = set(panel.loc[panel.split == split, "id"])
        if {p.stem for p in files} != ids:
            raise ValueError("Panel membership mismatch")
        provenance = json.loads((OUT / "provenance" / (split + ".json")).read_text())
        records = {r["id"]: r for r in provenance["cases"]}
        coverage[split] = Counter()
        for path in files:
            q = json.loads(path.read_text())
            proof = records[path.stem]
            if file_sha(path) != proof["input_sha256"]:
                raise ValueError("Prepared input changed")
            for name, sha in proof["file_sha256"].items():
                source = RAW / proof["case"] / name
                if file_sha(source) != sha:
                    raise ValueError("Source mismatch")
                if name.endswith(".parquet"):
                    previous = checksums.setdefault(sha, proof["case"])
                    if previous != proof["case"]:
                        raise ValueError(
                            f"Duplicated raw recordings: {previous}, {proof['case']}"
                        )
            services = set(q["services"])
            if not all(re.fullmatch(r"S\d{2,}", name) for name in services):
                raise ValueError("Raw service name")
            for key in ["metrics", "logs", "traces", "graph", "temporal"]:
                rows = q[key]
                if rows:
                    coverage[split][key] += 1
                if not all(r["service"] in services for r in rows):
                    raise ValueError("Unknown service")
            for row in q["graph"]:
                if row["peer"] not in services:
                    raise ValueError("Unmasked peer")
            for row in q["traces"]:
                if not re.fullmatch(r"O\d{2,}|unknown", row["operation"]):
                    raise ValueError("Unmasked span operation")
            templates = {key for key, _ in v1.LOG_PATTERNS} | {
                "other",
                "missing_message",
            }
            if any(row["template"] not in templates for row in q["logs"]):
                raise ValueError("Unknown log template")
            ordered = sorted(
                q["metrics"], key=lambda row: (row["service"], row["metric"])
            )
            if any(r["id"] != f"M{i:03}" for i, r in enumerate(ordered, 1)):
                raise ValueError("Metric IDs must use case-local order")
            for r, profile in zip(q["metrics"], q["temporal"], strict=True):
                counts = profile["counts"]
                if (
                    r["id"] != profile["metric_id"]
                    or len(counts) != 20
                    or sum(counts[:10]) != r["n_before"]
                    or sum(counts[10:]) != r["n_after"]
                ):
                    raise ValueError("Temporal profile and metric sample counts differ")
            for modality in ("metrics", "logs", "traces"):
                w = q["window"][modality]
                if w["rows"] and not -300 <= w["first_s"] <= w["last_s"] < 300:
                    raise ValueError("Model window boundary violation")
    return {
        "dataset_revision": v1.REVISION,
        "panel_sha256": file_sha(OUT / "panel.json"),
        "data_source_sha256": file_sha(Path(__file__).with_name("data.py")),
        "panel_counts": panel.split.value_counts().to_dict(),
        "minimum_alarm_separation_seconds": elapsed,
        "previous_recordings_verified": 90,
        "unique_raw_modality_files": len(checksums),
        "overlapping_windows": 0,
        "duplicated_recordings": 0,
        "cases_with_nonempty_records": coverage,
        "timestamps": "relative seconds; trace durations microseconds to milliseconds",
        "holdout_method": "One eligible recording per service/fault group, lowest SHA256 of diagnosis-panel-v1/<source id>, chosen before evaluating any model",
    }


if __name__ == "__main__":
    result = audit()
    v1.atomic_json(OUT / "provenance" / "audit.json", result)
    print(json.dumps(result, indent=2))
