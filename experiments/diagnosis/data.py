"""Prepare opaque incident windows and separate evaluator labels for diagnosis."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, snapshot_download

from mlsd_2026 import diagnosis_data as v1

RAW = Path("data/raw/rcaeval")
OUT = Path("runs/diagnosis")
REPO = "phamquiluan/RCAEval"
FILES = ["inject_time.txt", "metrics.parquet", "logs.parquet", "traces.parquet"]


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan():
    verified = json.loads((RAW / "download_manifest.json").read_text())
    index = RAW / "cases.parquet"
    if verified["revision"] != v1.REVISION or file_sha(index) != next(
        r["sha256"] for r in verified["files"] if r["path"] == index.name
    ):
        raise ValueError("Index differs from verified dataset revision")
    index = pd.read_parquet(index)
    old = v1.split_index(index)
    train = old[old.split.isin(["development", "validation"])].copy()
    train["split"] = train.split.replace({"development": "dev"})
    fresh = index[
        (index.dataset == "RE2-TT") & index.has_logs & index.has_traces
    ].copy()
    fresh["priority"] = fresh.case.map(lambda name: sha("diagnosis-panel-v1/" + name))
    fresh = fresh.sort_values("priority").drop_duplicates(
        ["root_cause_service", "fault"]
    )
    fresh["split"] = "holdout"
    fresh["id"] = fresh.case.map(lambda name: "new-" + sha("opaque-id/" + name)[:8])
    if len(fresh) != 30:
        raise ValueError("Expected all 30 unseen service/fault groups")
    for row in fresh.itertuples():
        if (abs(old.inject_time - row.inject_time) < 600).any():
            raise ValueError("Test window overlaps a previous experiment")
    chosen = pd.concat([train, fresh]).sort_values(["split", "id"])
    if chosen.id.duplicated().any() or chosen.case.duplicated().any():
        raise ValueError("Reused case")
    for split, group in chosen.groupby("split"):
        if group.inject_time.sort_values().diff().min() < 600:
            raise ValueError("Overlapping windows in " + split)
    return chosen


def download(rows):
    expected = {f"{row.case}/{name}" for row in rows.itertuples() for name in FILES}
    info = HfApi().dataset_info(REPO, revision=v1.REVISION, files_metadata=True)
    files = {m.rfilename: m for m in info.siblings if m.rfilename in expected}
    if info.sha != v1.REVISION or set(files) != expected:
        raise ValueError("Incomplete pinned dataset")
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=v1.REVISION,
        allow_patterns=sorted(files),
        local_dir=RAW,
        max_workers=6,
    )
    for name, metadata in files.items():
        path = RAW / name
        if metadata.lfs:
            accepted = file_sha(path) == metadata.lfs.sha256
        else:
            content = path.read_bytes()
            git_blob = f"blob {len(content)}\0".encode() + content
            accepted = hashlib.sha1(git_blob).hexdigest() == metadata.blob_id
        if path.stat().st_size != metadata.size or not accepted:
            raise ValueError(f"Source digest mismatch for {name}")


def aliases(values, incident, prefix):
    values = sorted(set(values), key=lambda x: sha(f"{incident}/{prefix}/{x}"))
    return {value: f"{prefix}{i:02d}" for i, value in enumerate(values, 1)}


def summarize_metrics(frame, names):
    seconds = frame.pop("time")
    raw = frame.replace([np.inf, -np.inf], np.nan)
    pre, post = raw[seconds < 0], raw[seconds >= 0]
    med_pre, med_post = pre.median(), post.median()
    std, n_pre, n_post = pre.std(), pre.count(), post.count()
    scored = (med_post - med_pre).abs().div(std.where((pre.nunique() > 1) & (std > 0)))
    bin_no = ((seconds + 300) // 30).astype(int)
    grouped = raw.groupby(bin_no)
    bins = grouped.median().reindex(range(20))
    counts = grouped.count().reindex(range(20), fill_value=0)
    records, temporal = [], []
    # Keep the historical B1 tie order, while the evidence IDs are case-local.
    local_order = sorted(
        raw, key=lambda c: (names[c.rpartition("_")[0]], c.rpartition("_")[2])
    )
    index = {col: i for i, col in enumerate(local_order, 1)}
    for col in sorted(raw):
        i = index[col]
        service, _, metric = col.rpartition("_")
        eid = f"M{i:03d}"
        base = {"service": names[service], "metric": metric}
        records.append(
            {
                **base,
                "id": eid,
                "before": v1.number(med_pre[col]),
                "after": v1.number(med_post[col]),
                "n_before": int(n_pre[col]),
                "n_after": int(n_post[col]),
                "score": v1.number(scored[col]),
            }
        )
        values = bins[col]
        ref = values.iloc[:10].dropna()
        median = ref.median()
        # Context-free robust shift: relative to the distribution of pre-alarm bins.
        tolerance = max(
            3 * 1.4826 * (ref - median).abs().median(), abs(median) * 1e-6, 1e-12
        )
        observed = values.iloc[10:]
        anomalous = ((observed - median).abs() > tolerance) & observed.notna()
        onset = next(
            (30 * j for j in range(9) if anomalous.iloc[j : j + 2].all()), None
        )
        temporal.append(
            {
                **base,
                "id": f"V{i:03d}",
                "metric_id": eid,
                "bin_s": 30,
                "bins": [v1.number(x) for x in values],
                "counts": counts[col].astype(int).tolist(),
                "onset_s": onset if len(ref) >= 3 else None,
                "persistence": v1.number(anomalous.sum() / observed.count())
                if observed.count() and len(ref) >= 3
                else None,
            }
        )
    records.sort(key=lambda r: -(r["score"] if r["score"] is not None else -1))
    order = {row["id"]: i for i, row in enumerate(records)}
    temporal.sort(key=lambda r: order[r["metric_id"]])
    scored_records = [r for r in records if r["score"] is not None]
    ranking = list(
        dict.fromkeys([r["service"] for r in scored_records] + sorted(names.values()))
    )
    fault = v1.METRIC_TO_FAULT[scored_records[0]["metric"]] if scored_records else None
    return records, temporal, ranking, fault


def summarize_logs(frame):
    template = {s: v1.log_template(s) for s in frame.message.dropna().unique()}
    frame["template"] = frame.message.map(template)
    frame.loc[frame.message.isna(), "template"] = "missing_message"
    rows = v1.counts_by_period(frame, ["service", "template"]).to_dict("records")
    for i, row in enumerate(rows, 1):
        row["id"] = f"L{i:03d}"
    alerts = {label for label, _ in v1.LOG_PATTERNS[:4]}
    return sorted(
        rows,
        key=lambda r: (r["template"] not in alerts, -abs(r["after"] - r["before"])),
    )


def summarize_traces(frame, incident):
    frame = frame.drop_duplicates(["traceID", "spanID"]).copy()
    ops = aliases(frame.operationName.dropna().unique(), incident, "O")
    frame["operation"] = frame.operationName.map(ops).fillna("unknown")
    frame["duration_ms"] = frame.duration / 1000
    frame["is_error"] = frame.statusCode.notna() & frame.statusCode.ne(0)
    grouped = frame.groupby(["service", "operation", "period"])
    stats = grouped.agg(
        count=("duration", "size"),
        known=("statusCode", "count"),
        errors=("is_error", "sum"),
    )
    stats["p95"] = grouped.duration_ms.quantile(0.95)
    spans = []
    for i, ((service, op), group) in enumerate(stats.groupby(level=[0, 1]), 1):
        sides = group.droplevel([0, 1]).reindex(["before", "after"])
        a, b = sides.iloc[0], sides.iloc[1]
        na, nb = (
            int(a["count"]) if pd.notna(a["count"]) else 0,
            int(b["count"]) if pd.notna(b["count"]) else 0,
        )
        spans.append(
            {
                "id": f"T{i:03d}",
                "service": service,
                "operation": op,
                "n_before": na,
                "n_after": nb,
                "before_ms": v1.number(a.p95),
                "after_ms": v1.number(b.p95),
                "errors_before": int(a.errors) if na else 0,
                "errors_after": int(b.errors) if nb else 0,
                "unknown_before": na - int(a.known) if na else 0,
                "unknown_after": nb - int(b.known) if nb else 0,
            }
        )
    spans.sort(
        key=lambda r: (
            -abs(r["after_ms"] - r["before_ms"])
            if r["after_ms"] is not None and r["before_ms"] is not None
            else 1
        )
    )
    parents = frame[["traceID", "spanID", "service"]].rename(
        columns={"spanID": "parentSpanID"}
    )
    children = frame[
        frame.parentSpanID.notna()
        & ~frame.parentSpanID.str.fullmatch("0*").fillna(True)
    ][["traceID", "parentSpanID", "service", "period"]].rename(
        columns={"service": "peer"}
    )
    links = children.merge(parents, on=["traceID", "parentSpanID"], how="left")
    unresolved = int(links.service.isna().sum())
    edges = v1.counts_by_period(
        links.dropna(subset=["service"]).query("peer != service"), ["service", "peer"]
    ).to_dict("records")
    for i, row in enumerate(edges, 1):
        row["id"] = f"G{i:03d}"
    edges.sort(key=lambda r: -abs(r["after"] - r["before"]))
    return spans, edges, unresolved


def extract(folder, incident):
    origin = int((folder / "inject_time.txt").read_text())

    def subset(filename, column, scale=1):
        return pd.read_parquet(
            folder / (filename + ".parquet"),
            filters=[
                (column, ">=", (origin - 300) * scale),
                (column, "<", (origin + 300) * scale),
            ],
        )

    metrics = subset("metrics", "time")
    logs = subset("logs", "timestamp")
    traces = subset("traces", "startTime", 1_000_000)
    traces = traces[
        traces.duration.ge(0)
        & (traces.startTime + traces.duration < (origin + 300) * 1_000_000)
    ].copy()
    metrics["time"] -= origin
    logs["second"] = logs.timestamp - origin
    traces["second"] = traces.startTime / 1_000_000 - origin
    window = {
        key: v1.window_bounds(seconds)
        for key, seconds in [
            ("metrics", metrics.time),
            ("logs", logs.second),
            ("traces", traces.second),
        ]
    }
    window["periods_s"] = {"before": "[-300,0)", "after": "[0,300)"}
    metric_cols = [s for s in metrics if s.rpartition("_")[2] in v1.METRIC_TO_FAULT]
    services = {s.rpartition("_")[0] for s in metric_cols}
    names = aliases(services, incident, "S")

    # Match aliases to the observed metric catalogue; trim the instrumentation suffix only on an exact match.
    def canonical(value):
        if value in services or not isinstance(value, str):
            return value
        return (
            value.removesuffix("service")
            if value.removesuffix("service") in services
            else value
        )

    for frame, col in [(logs, "container_name"), (traces, "serviceName")]:
        distinct = {x: names.get(canonical(x)) for x in frame[col].dropna().unique()}
        frame["service"] = frame[col].map(distinct)
        frame["period"] = np.where(frame.second < 0, "before", "after")
    records, temporal, ranking, fault = summarize_metrics(
        metrics[["time", *metric_cols]].copy(), names
    )
    events = summarize_logs(logs.dropna(subset=["service"]).copy())
    spans, edges, missing = summarize_traces(
        traces.dropna(subset=["service"]), incident
    )
    window["unresolved_parent_links"] = missing
    return {
        "id": incident,
        "services": sorted(names.values()),
        "ranking": ranking,
        "b1_fault": fault,
        "window": window,
        "metrics": records,
        "logs": events,
        "traces": spans,
        "graph": edges,
        "temporal": temporal,
    }, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["dev", "validation", "holdout"],
        default=["dev", "validation"],
    )
    parser.add_argument("--download-holdout", action="store_true")
    args = parser.parse_args()
    rows = plan()
    v1.atomic_json(
        OUT / "panel.json",
        rows[["id", "dataset", "case", "inject_time", "split"]].to_dict("records"),
    )
    if args.download_holdout:
        download(rows[rows.split == "holdout"])
    for split in args.splits:
        labels, proofs = [], []
        for row in rows[rows.split == split].itertuples():
            folder = RAW / row.case
            if int((folder / "inject_time.txt").read_text()) != row.inject_time:
                raise ValueError("Index timestamp mismatch for " + row.id)
            case, names = extract(folder, row.id)
            path = OUT / split / (row.id + ".json")
            v1.atomic_json(path, case)
            labels.append(
                {
                    "id": row.id,
                    "service": names[row.root_cause_service],
                    "fault": row.fault,
                    "group": row.root_cause_service + "/" + row.fault,
                }
            )
            proofs.append(
                {
                    "id": row.id,
                    "case": row.case,
                    "inject_time": row.inject_time,
                    "file_sha256": {f: file_sha(folder / f) for f in FILES},
                    "input_sha256": file_sha(path),
                }
            )
            if len(labels) % 6 == 0:
                print(split, len(labels), flush=True)
        v1.atomic_json(OUT / "labels" / (split + ".json"), labels)
        v1.atomic_json(
            OUT / "provenance" / (split + ".json"),
            {
                "source": REPO,
                "revision": v1.REVISION,
                "index_sha256": file_sha(RAW / "cases.parquet"),
                "cases": proofs,
            },
        )


if __name__ == "__main__":
    main()
