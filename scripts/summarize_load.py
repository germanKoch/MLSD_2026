"""Recalculate the Kafka load table from a ZIP file or a directory of CSV files."""

import argparse
import csv
import math
from collections import Counter
from decimal import Decimal
from io import TextIOWrapper
from itertools import batched
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = (
    Path(__file__).resolve().parents[1] / "docs/incident-diagnosis/inference-load.zip"
)
TARGET_MS = {"B1": 250, "B2": 12000, "agent": 30000}
COMPLETE = {"ok", "partial", "abstain"}


def series(path):
    if path.is_dir():
        for file in sorted(path.glob("*.csv")):
            with file.open(newline="") as stream:
                yield file.stem, list(csv.DictReader(stream))
    else:
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith(".csv"):
                    with archive.open(name) as stream:
                        yield (
                            Path(name).stem,
                            list(csv.DictReader(TextIOWrapper(stream))),
                        )


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p / 100) - 1] if values else math.nan


def check_bursts(rows):
    ordered = sorted(rows, key=lambda row: float(row["start_s"]))
    previous_end = 0
    fast = 0
    for burst in batched(ordered, 4, strict=True):
        methods = [r["method"] for r in burst]
        if (
            methods != ["B1", "B1", "B1", "B2"]
            or float(burst[0]["start_s"]) < previous_end
        ):
            raise ValueError("Invalid or overlapping mixed burst")
        *baseline, model = [float(r["finish_s"]) for r in burst]
        fast += sum(t < model for t in baseline)
        previous_end = max(*baseline, model)
    print(f"Mixed: {fast}/{3 * len(rows) // 4} B1 replies arrived before their B2")


def summarize(path):
    seen = set()
    points = {method: [] for method in TARGET_MS}
    total = Decimal(0)
    print(
        "series      method    n  ack95_ms    p50_ms    p95_ms   done/s         USD  statuses"
    )
    for name, rows in series(path):
        if not rows:
            raise ValueError(f"{name}: no responses")
        ids = {row["request_id"] for row in rows}
        if len(ids) != len(rows) or ids & seen:
            raise ValueError(f"{name}: request IDs must be unique")
        seen.update(ids)
        duration = max(float(r["finish_s"]) for r in rows)
        methods = sorted({r["method"] for r in rows})
        if len(methods) > 1:
            check_bursts(rows)
        for method in methods:
            group = [r for r in rows if r["method"] == method]
            ack = [float(r["ack_ms"]) for r in group]
            times = [float(r["latency_ms"]) for r in group if r["status"] in COMPLETE]
            counts = Counter(r["status"] for r in group)
            usd = sum(Decimal(r["cost_usd"] or "0") for r in group)
            total += usd
            p95 = percentile(times, 95)
            print(
                f"{name:11} {method:6} {len(group):4} {percentile(ack, 95):9.3f} "
                f"{percentile(times, 50):9.2f} {p95:9.2f} {len(times) / duration:8.3f} "
                f"{usd:11.8f}  {dict(counts)}"
            )
            label = int(rows[0]["concurrency"]) if len(methods) == 1 else None
            points[method].append((label, p95))
    if not seen:
        raise ValueError(f"No CSV files in {path}")
    print(f"{len(seen)} requests, ${total:.9f} confirmed")
    return points


def plot(points, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, (method, target) in zip(axes, TARGET_MS.items()):
        unit, scale = ("мс", 1) if method == "B1" else ("с", 1000)
        data = sorted(points[method], key=lambda item: item[0] or math.inf)
        labels = [str(n) if n else "B1 + B2" for n, _ in data]
        values = [ms / scale for _, ms in data]
        colors = ["#245F82" if n else "#0B8175" for n, _ in data]
        bars = ax.bar(labels, values, width=0.63, color=colors)
        ax.bar_label(
            bars, labels=[f"{v:.1f}".replace(".", ",") for v in values], padding=3
        )
        limit = target / scale
        ax.set_ylim(0, 1.18 * max([limit, *values]))
        ax.axhline(limit, color="#B0461D", linestyle="--", linewidth=1.5)
        ax.text(
            0.03,
            limit,
            f"Цель ≤ {limit:g} {unit}",
            transform=ax.get_yaxis_transform(),
            color="#923712",
            va="bottom",
        )
        ax.set_title(
            f"{'Агент' if method == 'agent' else method} · p95, {unit}", weight="bold"
        )
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5EBEF")
    fig.suptitle(
        "Время от отправки запроса до получения отчёта через Kafka", weight="bold"
    )
    fig.supxlabel(
        "Запросов в работе. В смешанной серии одновременно стартуют три B1 и один B2.",
        fontsize=10,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument(
        "--plot", type=Path, help="Save a PNG using the eda dependency group"
    )
    args = parser.parse_args()
    points = summarize(args.source)
    if args.plot:
        plot(points, args.plot)
