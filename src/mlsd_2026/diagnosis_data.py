"""Prepare read-only evidence for the RCAEval incident diagnosis experiment."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REVISION = "afeacb11bcc94dadfd1c8f483ee4377b2b8b614e"
SERVICES = sorted(
    "adservice cartservice checkoutservice currencyservice emailservice frontend "
    "paymentservice productcatalogservice recommendationservice shippingservice redis".split()
)
METRIC_TO_FAULT = {
    "cpu": "cpu",
    "mem": "mem",
    "diskio": "disk",
    "socket": "socket",
    "latency-90": "delay",
    "latency-50": "delay",
    "workload": "delay",
    "error": "loss",
}
# Return literal category names only. Raw text, user IDs, URLs and payloads never
# enter a model input. Remove instrumentation of the fault injector entirely.
INJECTOR = re.compile(
    r"\b(?:chaos|stress-ng|inject(?:or|ion|ed|ing)?|pumba|tc qdisc)\b", re.I
)
LOG_PATTERNS = [
    ("timeout", r"timeout|timed out|deadline exceeded"),
    (
        "connection_failure",
        r"connection refused|connection reset|broken pipe|unavailable",
    ),
    ("resource_error", r"out of memory|no space left|too many open files"),
    ("other_error", r"\b(?:error|failed|failure|exception|panic|fatal)\b"),
    ("completed", r"successful|request complete|completed request"),
    ("received", r"request started|received request|received ad request"),
]
KNOWN_METHODS = set(
    "Convert GetProduct ListProducts GetSupportedCurrencies GetCart ListRecommendations "
    "GetAds AddItem GetQuote PlaceOrder Charge ShipOrder EmptyCart SendOrderConfirmation "
    "Export Check".split()
)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def split_index(index):
    rows = index.loc[index["dataset"] == "RE2-OB"].sort_values("case").copy()
    services = sorted(rows["root_cause_service"].unique())
    faults = sorted(rows["fault"].unique())
    rng = random.Random(42)
    rng.shuffle(services)
    rng.shuffle(faults)
    rows["split"] = "development"
    for i, fault in enumerate(faults):
        for offset, split in [(0, "validation"), (1, "test")]:
            service = services[(i + offset) % len(services)]
            rows.loc[
                (rows.fault == fault) & (rows.root_cause_service == service), "split"
            ] = split
    ids = [f"ob-{i:03}" for i in range(1, len(rows) + 1)]
    random.Random(712).shuffle(ids)
    rows["id"] = ids
    return rows


def fit_b0(manifest):
    dev = [row for row in manifest if row["split"] == "development"]
    counts = Counter(row["service"] for row in dev)
    faults = Counter(row["fault"] for row in dev)
    # Alphabetical tie-breaking; catalogue includes services with zero prior.
    return sorted(SERVICES, key=lambda s: (-counts[s], s)), min(
        faults, key=lambda f: (-faults[f], f)
    )


def number(value):
    return float(f"{value:.6g}") if pd.notna(value) and np.isfinite(value) else None


def window_bounds(seconds):
    # Relative seconds in the visible window only. An empty boundary second in an
    # event stream is a coverage warning, not proof of collector downtime.
    start = float(seconds.min()) if len(seconds) else None
    end = float(seconds.max()) if len(seconds) else None
    return {
        "first_s": start,
        "last_s": end,
        "rows": len(seconds),
        "boundary_seconds_seen": bool(
            start is not None and start < -299 and end >= 299
        ),
    }


def summarize_metrics(frame):
    before = frame[frame["second"] < 0]
    after = frame[frame["second"] >= 0]
    records = []
    for column in sorted(frame):
        service, sep, metric = column.rpartition("_")
        if not sep or service not in SERVICES or metric not in METRIC_TO_FAULT:
            continue
        a = before[column].replace([np.inf, -np.inf], np.nan).dropna()
        b = after[column].replace([np.inf, -np.inf], np.nan).dropna()
        low, high = number(a.median()), number(b.median())
        std = a.std()
        # Skip constant or missing pre-signal series in B1. Keep the row for tools.
        score = None
        if low is not None and high is not None and a.nunique() > 1 and std > 0:
            score = number(abs(b.median() - a.median()) / std)
        records.append(
            {
                "id": f"M{len(records) + 1:02}",
                "service": service,
                "metric": metric,
                "before": low,
                "after": high,
                "score": score,
                "n_before": len(a),
                "n_after": len(b),
            }
        )
    records.sort(key=lambda r: -(r["score"] if r["score"] is not None else -1))
    scored = [r for r in records if r["score"] is not None]
    ranking = list(dict.fromkeys([r["service"] for r in scored] + SERVICES))
    fault = METRIC_TO_FAULT[scored[0]["metric"]] if scored else None
    return records, ranking, fault


def log_template(message):
    if not isinstance(message, str) or not message.strip():
        return "missing_message"
    if INJECTOR.search(message):
        return None
    for label, pattern in LOG_PATTERNS:
        if re.search(pattern, message, re.I):
            return label
    return "other"


def counts_by_period(frame, keys):
    table = frame.groupby([*keys, "period"]).size().unstack(fill_value=0)
    return table.reindex(columns=["before", "after"], fill_value=0).reset_index()


def summarize_logs(frame):
    data = frame.loc[
        frame.container_name.isin(SERVICES), ["container_name", "message", "second"]
    ].copy()
    vocabulary = {
        message: log_template(message) for message in data.message.dropna().unique()
    }
    data["template"] = data.message.map(vocabulary)
    data.loc[data.message.isna(), "template"] = "missing_message"
    data["period"] = np.where(data.second < 0, "before", "after")
    table = counts_by_period(
        data.rename(columns={"container_name": "service"}), ["service", "template"]
    )
    records = table.to_dict("records")
    for i, row in enumerate(records, 1):
        row["id"] = f"L{i:02}"
    alerts = {label for label, _ in LOG_PATTERNS[:4]}
    return sorted(
        records,
        key=lambda r: (r["template"] not in alerts, -abs(r["after"] - r["before"])),
    )


def safe_operation(raw):
    if raw == "frontend":
        return "frontend"
    method = str(raw).rsplit("/", 1)[-1]
    return method if method in KNOWN_METHODS else "other"


def completed_spans(frame, signal_s):
    """Keep spans whose start and completion are visible in the same half-window."""
    signal = signal_s * 1_000_000
    start = frame.startTime
    cutoff = np.where(start.lt(signal).fillna(False), signal, signal + 300_000_000)
    keep = (
        start.between(signal - 300_000_000, signal + 300_000_000, inclusive="left")
        & frame.duration.ge(0)
        & frame.duration.lt(cutoff - start)
    )
    spans = frame.loc[keep].copy()
    spans["period"] = np.where(spans.startTime < signal, "before", "after")
    return spans


def trace_graph(frame, id_width):
    parents = frame[["traceID", "spanID", "period", "service"]].rename(
        columns={"spanID": "parentSpanID"}
    )
    children = frame.loc[
        frame.parentSpanID.notna()
        & ~frame.parentSpanID.str.fullmatch("0*").fillna(True),
        ["traceID", "parentSpanID", "service", "period"],
    ].rename(columns={"service": "peer"})
    links = children.merge(
        parents, on=["traceID", "parentSpanID", "period"], how="left"
    )
    unresolved = int(links.service.isna().sum())
    matched = links.dropna(subset=["service"]).query("peer != service")
    edges = counts_by_period(matched, ["service", "peer"]).to_dict("records")
    for i, row in enumerate(edges, 1):
        row["id"] = f"G{i:0{id_width}d}"
    edges.sort(key=lambda r: -abs(r["after"] - r["before"]))
    return edges, unresolved


def summarize_traces(frame):
    if "period" not in frame:
        # Older callers supply relative seconds instead of a prepared period.
        frame = completed_spans(
            frame.assign(startTime=(frame.second * 1_000_000).round()), 0
        )
    frame = frame.drop_duplicates(["traceID", "spanID"]).copy()
    frame["service"] = frame.serviceName.replace({"frontendservice": "frontend"})
    frame = frame[frame.service.isin(SERVICES)].copy()
    frame["operation"] = frame.operationName.map(
        {s: safe_operation(s) for s in frame.operationName.unique()}
    )
    frame["duration_ms"] = frame.duration / 1000
    frame["error"] = frame.statusCode.notna() & frame.statusCode.ne(0)
    stats = frame.groupby(["service", "operation", "period"]).agg(
        count=("duration", "size"),
        known=("statusCode", "count"),
        errors=("error", "sum"),
        p95=("duration_ms", lambda s: s.quantile(0.95)),
    )
    rows = []
    for (service, operation), group in stats.groupby(level=[0, 1]):
        by_period = group.droplevel([0, 1]).reindex(["before", "after"])
        pre, post = by_period.loc["before"], by_period.loc["after"]
        n_pre = int(pre["count"]) if pd.notna(pre["count"]) else 0
        n_post = int(post["count"]) if pd.notna(post["count"]) else 0
        rows.append(
            {
                "id": f"T{len(rows) + 1:02}",
                "service": service,
                "operation": operation,
                "n_before": n_pre,
                "n_after": n_post,
                "before_ms": number(pre.p95),
                "after_ms": number(post.p95),
                "unknown_after": n_post - int(post.known) if n_post else 0,
                "errors_after": int(post.errors) if n_post else 0,
            }
        )

    def shift(row):
        pre, post = row["before_ms"], row["after_ms"]
        return abs(post - pre) if pre is not None and post is not None else -1

    rows.sort(key=shift, reverse=True)

    edges, unresolved = trace_graph(frame, 2)
    return rows, edges, unresolved


def case_evidence(folder, neutral_id, inject_time):
    # Each summary receives only the allowed interval. Absolute time and folder
    # name are excluded from the compact representation given to the models.
    metrics = pd.read_parquet(folder / "metrics.parquet")
    metrics["second"] = metrics.time - inject_time
    metrics = metrics[metrics.second.between(-300, 300, inclusive="left")]
    logs = pd.read_parquet(folder / "logs.parquet")
    logs["second"] = logs.timestamp - inject_time
    logs = logs[logs.second.between(-300, 300, inclusive="left")]
    traces = completed_spans(pd.read_parquet(folder / "traces.parquet"), inject_time)
    traces["second"] = (traces.startTime - inject_time * 1_000_000) / 1_000_000
    window = {
        key: window_bounds(data.second)
        for key, data in [("metrics", metrics), ("logs", logs), ("traces", traces)]
    }
    window["periods_s"] = {"before": "[-300,0)", "after": "[0,300)"}
    records, ranking, fault = summarize_metrics(metrics)
    spans, edges, unresolved = summarize_traces(traces)
    window["unresolved_parent_links"] = unresolved
    return {
        "id": neutral_id,
        "services": SERVICES,
        "ranking": ranking,
        "b1_fault": fault,
        "window": window,
        "metrics": records,
        "logs": summarize_logs(logs),
        "traces": spans,
        "graph": edges,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/rcaeval"))
    parser.add_argument("--out", type=Path, default=Path("runs/initial_diagnosis"))
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["development", "validation", "test"],
        default=["development", "validation"],
    )
    args = parser.parse_args()
    revision = json.loads((args.data / "download_manifest.json").read_text())[
        "revision"
    ]
    if revision != REVISION:
        raise ValueError("Unexpected RCAEval revision")
    rows = split_index(pd.read_parquet(args.data / "cases.parquet"))
    manifest = [
        {
            "id": r.id,
            "split": r.split,
            "service": r.root_cause_service,
            "fault": r.fault,
        }
        for r in rows.itertuples()
    ]
    atomic_json(args.out / "manifest.json", manifest)
    selected = rows[rows.split.isin(args.splits)]
    for i, case in enumerate(selected.itertuples(), 1):
        folder = args.data / case.case
        timestamp = int((folder / "inject_time.txt").read_text())
        if timestamp != case.inject_time:
            raise ValueError("Timestamp mismatch for " + case.id)
        result = case_evidence(folder, case.id, timestamp)
        atomic_json(args.out / "cases" / f"{case.id}.json", result)
        if i == 1 or i % 12 == 0:
            print(f"Prepared {i}/{len(selected)}", flush=True)
    provenance = {
        "dataset_revision": revision,
        "splits": args.splits,
        "count": len(selected),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    atomic_json(args.out / "data_provenance.json", provenance)


if __name__ == "__main__":
    main()
