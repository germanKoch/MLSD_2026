"""Compare newly prepared evidence with archived inputs. Reads data, makes no API calls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import exclusive
import pandas as pd

import data
from mlsd_2026 import diagnosis_data as initial


def read(path):
    return json.loads(path.read_text())


def compare(task):
    series, split, record, case_file, sidecar_file = task
    r = SimpleNamespace(**record)
    folder = data.RAW / r.case
    old = read(case_file)
    if series == "initial":
        new = initial.case_evidence(folder, r.id, r.inject_time)
    else:
        new, _ = data.extract(folder, r.id)
    if any(old[k] != new[k] for k in old if k not in ("window", "traces", "graph")):
        raise ValueError(f"Unrelated input drift: {r.id}")
    old_window, new_window = old["window"], new["window"]
    if any(old_window[k] != new_window[k] for k in ("logs", "metrics")):
        raise ValueError(f"Non-trace window drift: {r.id}")

    def spans(case):
        return sum(row["n_before"] + row["n_after"] for row in case["traces"])

    def links(case):
        return sum(row["before"] + row["after"] for row in case["graph"])

    return {
        "series": series,
        "split": split,
        "cases": 1,
        "inputs_changed": int(new != old),
        "old_spans": spans(old),
        "removed_spans": spans(old) - spans(new),
        "trace_cases": int(old["traces"] != new["traces"]),
        "graph_cases": int(old["graph"] != new["graph"]),
        "removed_edges": links(old) - links(new),
        "self_cases": int(read(sidecar_file) != exclusive.extract(r))
        if sidecar_file
        else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=Path("runs/initial_diagnosis"))
    parser.add_argument("--extended", type=Path, default=data.OUT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    receipt = read(data.RAW / "download_manifest.json")
    hashes = {f["path"]: f["sha256"] for f in receipt["files"]}
    index_path = data.RAW / "cases.parquet"
    if (
        receipt["revision"] != initial.REVISION
        or data.file_sha(index_path) != hashes[index_path.name]
    ):
        raise ValueError("Unexpected RCAEval index")
    index = pd.read_parquet(index_path)
    tasks = [
        ("initial", r["split"], r, args.initial / "cases" / (r["id"] + ".json"), None)
        for r in initial.split_index(index).to_dict("records")
    ]
    for r in read(args.extended / "panel.json"):
        split, file = r["split"], r["id"] + ".json"
        tasks.append(
            (
                "extended",
                split,
                r,
                args.extended / split / file,
                args.extended / "exclusive" / split / file,
            )
        )
    for split in ("dev", "validation", "holdout"):
        proof = read(args.extended / "provenance" / (split + ".json"))
        for r in proof["cases"]:
            key = r["case"] + "/traces.parquet"
            hashes[key] = r["file_sha256"]["traces.parquet"]
    for case in sorted({task[2]["case"] for task in tasks}):
        key = case + "/traces.parquet"
        if data.file_sha(data.RAW / key) != hashes[key]:
            raise ValueError("Raw trace checksum mismatch: " + key)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(compare, tasks))
    print(pd.DataFrame(rows).groupby(["series", "split"]).sum().to_string())

    ss = read(args.extended / "transfer/panel.json")
    for row in ss:
        case = read(args.extended / "transfer/cases" / (row["id"] + ".json"))
        if (
            case["traces"]
            or case["graph"]
            or (data.RAW / row["case"] / "traces.parquet").exists()
        ):
            raise ValueError("Unexpected traces in SS")
    print(f"SS: {len(ss)} incidents without traces")
    example = data.RAW / "re2tt_ts-order-service_mem_1"
    signal = int((example / "inject_time.txt").read_text())
    us = signal * 1_000_000
    spans = pd.read_parquet(
        example / "traces.parquet",
        filters=[
            ("serviceName", "==", "ts-auth-service"),
            ("operationName", "==", "POST /api/v1/users/login"),
            ("startTime", ">=", us - 300_000_000),
            ("startTime", "<", us),
        ],
    )
    old = spans[
        spans.duration.ge(0) & (spans.startTime + spans.duration < us + 300_000_000)
    ]
    new = initial.completed_spans(spans, signal)
    for policy, sample in [("historical", old), ("corrected", new)]:
        sample = sample.drop_duplicates(["traceID", "spanID"])
        print(
            f"login before, {policy}: {len(sample)} spans, p95 {sample.duration.quantile(0.95) / 1000:.4f} ms"
        )


if __name__ == "__main__":
    main()
