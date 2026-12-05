"""Compute observed exclusive span durations from anonymized incident windows."""

import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data import OUT, RAW, aliases, file_sha, plan, v1


def exclusive_duration(spans):
    """Subtract the union of clipped *direct* child intervals from each span."""
    spans = spans.drop_duplicates(["traceID", "spanID"]).reset_index(drop=True).copy()
    spans["end"] = spans.startTime + spans.duration
    spans["index"] = spans.index
    has_parent = spans.parentSpanID.notna() & ~spans.parentSpanID.str.fullmatch(
        "0*"
    ).fillna(True)
    children = spans.loc[
        has_parent, ["traceID", "parentSpanID", "startTime", "end", "index"]
    ]
    parents = spans[["traceID", "spanID", "startTime", "end", "index"]].rename(
        columns={
            "spanID": "parentSpanID",
            "startTime": "parent_start",
            "end": "parent_end",
            "index": "parent",
        }
    )
    links = children.merge(parents, on=["traceID", "parentSpanID"], how="left")
    matched = links.parent.notna() & links.parent.ne(links["index"])
    spans["has_parent"] = has_parent
    spans["matched_parent"] = spans.index.isin(links.loc[matched, "index"])
    links = links.loc[matched].copy()
    links["lo"] = np.maximum(links.startTime, links.parent_start)
    links["hi"] = np.minimum(links.end, links.parent_end)
    segments = links.loc[links.hi > links.lo].sort_values(["parent", "lo", "hi"])
    frontier = segments.groupby("parent").hi.cummax().shift()
    previous = frontier.where(segments.parent.eq(segments.parent.shift()), segments.lo)
    added = (segments.hi - np.maximum(segments.lo, previous)).clip(lower=0)
    occupied = added.groupby(segments.parent).sum()
    spans["has_children"] = spans.index.isin(occupied.index)
    spans["self_ms"] = (
        spans.duration - spans.index.to_series().map(occupied).fillna(0)
    ) / 1000
    if spans.self_ms.lt(0).any():
        raise ValueError("Exclusive time exceeds parent duration")
    return spans


def summaries(frame, keys):
    groups = frame.groupby([*keys, "period"])
    stats = groups.agg(
        n=("self_ms", "size"),
        median_ms=("self_ms", "median"),
        n_with_children=("has_children", "sum"),
        parent_refs=("has_parent", "sum"),
        matched_parent_refs=("matched_parent", "sum"),
    )
    stats["p95_ms"] = groups.self_ms.quantile(0.95)
    wide = stats.unstack("period")
    rows = []
    for key, line in wide.iterrows():
        values = (key,) if isinstance(key, str) else key
        item = dict(zip(keys, values, strict=True))
        for stat in stats.columns:
            for period in ("before", "after"):
                value = line.get((stat, period))
                item[f"{stat}_{period}"] = (
                    v1.number(value)
                    if stat.endswith("_ms")
                    else int(value)
                    if pd.notna(value)
                    else 0
                )
        before, after = item["p95_ms_before"], item["p95_ms_after"]
        item["delta_p95_ms"] = (
            v1.number(after - before)
            if before is not None and after is not None
            else None
        )
        rows.append(item)
    return rows


def extract(row):
    folder = RAW / row.case
    columns = pq.ParquetFile(folder / "metrics.parquet").schema.names
    services = {
        k.rpartition("_")[0]
        for k in columns
        if k.rpartition("_")[2] in v1.METRIC_TO_FAULT
    }
    names = aliases(services, row.id, "S")
    start = (row.inject_time - 300) * 1_000_000
    signal = row.inject_time * 1_000_000
    end = (row.inject_time + 300) * 1_000_000
    spans = pd.read_parquet(
        folder / "traces.parquet",
        columns=[
            "traceID",
            "spanID",
            "parentSpanID",
            "startTime",
            "duration",
            "serviceName",
            "operationName",
        ],
        filters=[("startTime", ">=", start), ("startTime", "<", end)],
    )
    spans = spans[spans.duration.ge(0) & (spans.startTime + spans.duration < end)]
    frame = exclusive_duration(spans)
    service_ids = {
        s: names.get(s, names.get(s.removesuffix("service")))
        for s in frame.serviceName.dropna().unique()
    }
    frame["service"] = frame.serviceName.map(service_ids)
    frame = frame.dropna(subset=["service"]).copy()
    ops = aliases(frame.operationName.dropna().unique(), row.id, "O")
    frame["operation"] = frame.operationName.map(ops).fillna("unknown")
    frame["period"] = np.where(frame.startTime < signal, "before", "after")
    service_rows = summaries(frame, ["service"])
    op_rows = summaries(frame, ["service", "operation"])

    def shift(item):
        delta = item["delta_p95_ms"]
        return abs(delta) if delta is not None else -1

    best = {}
    for item in sorted(op_rows, key=shift, reverse=True):
        best.setdefault(item["service"], item)
    rows = [{**s, "operation": None} for s in service_rows] + list(best.values())
    rows.sort(key=lambda x: (x["service"], x.get("operation") or ""))
    for i, item in enumerate(rows, 1):
        item["id"] = f"X{i:03d}"
    rows.sort(key=shift, reverse=True)
    coverage = {}
    for period, part in frame.groupby("period"):
        n_ref = int(part.has_parent.sum())
        matched = int(part.matched_parent.sum())
        coverage[period] = {
            "spans": len(part),
            "parent_refs": n_ref,
            "matched_parent_refs": matched,
            "matched_fraction": v1.number(matched / n_ref) if n_ref else None,
            "spans_with_observed_child_time": int(part.has_children.sum()),
        }
    return {"records": rows, "coverage": coverage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["dev", "validation", "holdout"],
        default=["dev", "validation", "holdout"],
    )
    opts = parser.parse_args()
    for split in opts.splits:
        records = []
        for row in plan().query("split == @split").itertuples():
            result = extract(row)
            path = OUT / "exclusive" / split / (row.id + ".json")
            v1.atomic_json(path, result)
            records.append(
                {
                    "id": row.id,
                    "source_sha256": file_sha(RAW / row.case / "traces.parquet"),
                    "sidecar_sha256": file_sha(path),
                }
            )
            if len(records) % 6 == 0:
                print(split, len(records), flush=True)
        v1.atomic_json(OUT / "provenance" / ("exclusive_" + split + ".json"), records)


if __name__ == "__main__":
    main()
