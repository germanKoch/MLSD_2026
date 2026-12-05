"""Preregister and prepare the independent RE2-SS transfer panel (metrics and logs)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, snapshot_download

from data import (
    OUT,
    RAW,
    REPO,
    aliases,
    file_sha,
    sha,
    summarize_logs,
    summarize_metrics,
    v1,
)

TARGET = OUT / "transfer"
FILES = ["inject_time.txt", "metrics.parquet", "logs.parquet"]
SALT = "diagnosis-ss-transfer-v1/"


def panel():
    index = pd.read_parquet(RAW / "cases.parquet")
    catalogue = index[index.dataset == "RE2-SS"].copy()
    previous = index[index.dataset.isin(["RE2-OB", "RE2-TT"])]
    # Compare all earlier recordings, including ones never used for selection.
    eligible = catalogue[
        catalogue.has_logs
        & ~catalogue.has_traces
        & catalogue.inject_time.map(
            lambda t: (abs(previous.inject_time - t) >= 600).all()
        )
    ].copy()
    eligible["priority"] = eligible.case.map(lambda name: sha(SALT + name))
    selected = (
        eligible.sort_values("priority")
        .drop_duplicates(["root_cause_service", "fault"])
        .copy()
    )
    selected["id"] = selected.case.map(
        lambda name: "x-" + sha("opaque-transfer/" + name)[:8]
    )
    if (
        len(selected) != 30
        or selected.id.duplicated().any()
        or selected.inject_time.sort_values().diff().min() < 600
    ):
        raise ValueError("Expected 30 distinct, disjoint service/fault groups")
    return selected.sort_values("id")


def download(rows):
    expected = {f"{r.case}/{name}" for r in rows.itertuples() for name in FILES}
    info = HfApi().dataset_info(REPO, revision=v1.REVISION, files_metadata=True)
    files = {m.rfilename: m for m in info.siblings if m.rfilename in expected}
    if info.sha != v1.REVISION or set(files) != expected:
        raise ValueError("Incomplete source snapshot")
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=v1.REVISION,
        allow_patterns=sorted(files),
        local_dir=RAW,
        max_workers=6,
    )
    for name, meta in files.items():
        path = RAW / name
        if meta.lfs:
            valid = file_sha(path) == meta.lfs.sha256
        else:
            blob = path.read_bytes()
            valid = (
                hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
                == meta.blob_id
            )
        if path.stat().st_size != meta.size or not valid:
            raise ValueError("Bad source hash: " + name)


def extract(row):
    folder = RAW / row.case
    if int((folder / "inject_time.txt").read_text()) != row.inject_time:
        raise ValueError("Alarm timestamp disagrees with index")

    def window(name, col):
        return pd.read_parquet(
            folder / name,
            filters=[
                (col, ">=", row.inject_time - 300),
                (col, "<", row.inject_time + 300),
            ],
        )

    metrics = window("metrics.parquet", "time")
    logs = window("logs.parquet", "timestamp")
    metrics["time"] -= row.inject_time
    logs["second"] = logs.timestamp - row.inject_time
    metric_cols = [c for c in metrics if c.rpartition("_")[2] in v1.METRIC_TO_FAULT]
    names = aliases({c.rpartition("_")[0] for c in metric_cols}, row.id, "S")
    logs["service"] = logs.container_name.map(names)
    logs["period"] = np.where(logs.second < 0, "before", "after")
    events = summarize_logs(logs.dropna(subset=["service"]).copy())
    records, temporal, ranking, fault = summarize_metrics(
        metrics[["time", *metric_cols]].copy(), names
    )
    bounds = {
        "metrics": v1.window_bounds(metrics.time),
        "logs": v1.window_bounds(logs.second),
        "traces": v1.window_bounds(pd.Series(dtype=float)),
        "periods_s": {"before": "[-300,0)", "after": "[0,300)"},
        "unresolved_parent_links": None,
    }
    return {
        "id": row.id,
        "services": sorted(names.values()),
        "ranking": ranking,
        "b1_fault": fault,
        "window": bounds,
        "metrics": records,
        "logs": events,
        "traces": [],
        "graph": [],
        "temporal": temporal,
    }, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    rows = panel()
    raw_panel = rows[["id", "dataset", "case", "inject_time"]].to_dict("records")
    v1.atomic_json(TARGET / "panel.json", raw_panel)
    if args.plan_only:
        print(file_sha(TARGET / "panel.json"), len(rows))
        return
    if args.download:
        download(rows)
    old = json.loads((RAW / "download_manifest.json").read_text())
    if old["revision"] != v1.REVISION:
        raise ValueError("Root dataset revision mismatch")
    known = {f["sha256"] for f in old["files"] if f["path"].endswith(".parquet")}
    for row in json.loads((OUT / "provenance" / "holdout.json").read_text())["cases"]:
        known.update(
            digest
            for name, digest in row["file_sha256"].items()
            if name.endswith(".parquet")
        )
    labels, artifacts = [], []
    for row in rows.itertuples():
        q, names = extract(row)
        if not q["metrics"] or not q["logs"] or q["traces"] or q["graph"]:
            raise ValueError("Unexpected modality availability for " + row.id)
        for source in ["metrics", "logs"]:
            w = q["window"][source]
            if not -300 <= w["first_s"] <= w["last_s"] < 300:
                raise ValueError("Window violation")
        path = TARGET / "cases" / (row.id + ".json")
        v1.atomic_json(path, q)
        files = {f: file_sha(RAW / row.case / f) for f in FILES}
        for f, h in files.items():
            if f.endswith(".parquet"):
                if h in known:
                    raise ValueError("Duplicate telemetry source: " + row.id)
                known.add(h)
        labels.append(
            {
                "id": row.id,
                "service": names[row.root_cause_service],
                "fault": row.fault,
                "group": row.root_cause_service + "/" + row.fault,
            }
        )
        artifacts.append(
            {
                "id": row.id,
                "case": row.case,
                "source_sha256": files,
                "input_sha256": file_sha(path),
            }
        )
    v1.atomic_json(TARGET / "labels.json", labels)
    v1.atomic_json(
        TARGET / "provenance.json",
        {
            "source": REPO,
            "revision": v1.REVISION,
            "salt": SALT,
            "panel_sha256": file_sha(TARGET / "panel.json"),
            "data_sha256": file_sha(Path(__file__)),
            "window_seconds": [-300, 300],
            "previous_window_overlaps": 0,
            "repeated_modality_sha256": 0,
            "available_modalities": ["metrics", "logs"],
            "absent_modalities": ["traces", "graph"],
            "used_holdout_predictions_for_selection": False,
            "cases": artifacts,
        },
    )
    print(
        f"Prepared {len(labels)} windows; panel SHA256 {file_sha(TARGET / 'panel.json')}"
    )


if __name__ == "__main__":
    main()
