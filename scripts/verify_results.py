"""Recalculate the main diagnostic metrics from the two published archives, offline."""

import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

DOCS = Path(__file__).resolve().parents[1] / "docs/incident-diagnosis"
INITIAL = "3e116fa61e19a6de1a57c99ffb4b94816a447f318c80b7f749deb3790e4dfbfd"
TRANSFER = "9ff7f41e80093a3f869047d2c067d3cf916608400ade1634e7349cc962c7298f"


def load_archive(path, checksum, prefixes):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Archive checksum mismatch: {path}")
    with tarfile.open(path, "r|gz") as archive:
        return {
            entry.name: json.load(archive.extractfile(entry))
            for entry in archive
            if entry.name.endswith(".json") and entry.name.startswith(prefixes)
        }


def saved_b3(data, split, panel):
    """The compact agent logged B3's top three services before asking the model."""
    ranks = {}
    for run in panel["cheap_only"]:
        trial = data[f"trials/{split}/{run}.json"]
        for step in trial["prediction"]["tool_trace"]:
            if "by_peer_change" in step["observation"]:
                ranks[trial["id"]] = step["observation"]["by_peer_change"]
                break
    return ranks


def print_scores(split, method, rows):
    # Rows contain separate ground truth, predicted service ranking and fault, and usage.
    ac1 = ac3 = joint = 0
    elapsed, costs = [], []
    for truth, rank, fault, seconds, usd in rows:
        first = bool(rank) and rank[0] == truth["service"]
        ac1 += first
        ac3 += truth["service"] in rank[:3]
        joint += first and fault == truth["fault"]
        costs.append(usd)
        if seconds is not None:
            elapsed.append(seconds)
    p50 = f"{median(elapsed):.2f}" if elapsed else "-"
    pair = str(joint) if method != "B3" else "-"
    print(
        f"{split:14} {method:5} {len(rows):4} {ac1:4} {ac3:4} {pair:>5} "
        f"{p50:>7} {mean(costs):.6f}"
    )


def scored_trial(truth, trial):
    prediction = trial["prediction"]
    rank = [prediction.get("service"), *(prediction.get("alternatives") or [])]
    if prediction["status"] != "ok":
        rank = []
    usage = trial.get("usage", trial)
    return (
        truth,
        rank,
        prediction.get("fault"),
        usage.get("elapsed_s", trial.get("elapsed")),
        usage["cost"],
    )


def initial_results():
    data = load_archive(
        DOCS / "experiment.tar.gz",
        INITIAL,
        (
            "cases/",
            "manifest.json",
            "frozen.json",
            "trials/test/",
            "trials/validation/",
        ),
    )
    manifest, frozen = data["manifest.json"], data["frozen.json"]
    development = [r for r in manifest if r["split"] == "development"]
    counts = Counter(r["service"] for r in development)
    b0 = sorted(counts, key=lambda service: (-counts[service], service))
    faults = Counter(r["fault"] for r in development)
    b0_fault = min(faults, key=lambda fault: (-faults[fault], fault))
    for split in ("validation", "test"):
        labels = {r["id"]: r for r in manifest if r["split"] == split}
        rows = defaultdict(list)
        for incident, truth in labels.items():
            case = data[f"cases/{incident}.json"]
            rows["B0"].append((truth, b0, b0_fault, None, 0))
            rows["B1"].append((truth, case["ranking"], case["b1_fault"], None, 0))
        for name, trial in data.items():
            if (
                name.startswith(f"trials/{split}/")
                and trial["model"] == frozen["model"]
            ):
                method = trial["method"]
                variant = "fixed" if method == "B2" else frozen["variant"]
                if trial["variant"] == variant:
                    rows[method].append(scored_trial(labels[trial["id"]], trial))
        for method in ("B0", "B1", "B2", "agent"):
            print_scores(f"OB {split}", method, rows[method])


def transfer_results():
    windows = ("labels/", "holdout/", "transfer/", "panels/")
    trials = ("trials/holdout/", "trials/transfer/")
    data = load_archive(DOCS / "agent_v2/evidence.tar.gz", TRANSFER, windows + trials)
    for split, app, cases, label_file in [
        ("holdout", "TT", "holdout", "labels/holdout.json"),
        ("transfer", "SS", "transfer/cases", "transfer/labels.json"),
    ]:
        labels = {r["id"]: r for r in data[label_file]}
        panel = data[f"panels/{split}.json"]
        b3 = saved_b3(data, split, panel)
        rows = defaultdict(list)
        for incident, truth in labels.items():
            case = data[f"{cases}/{incident}.json"]
            rows["B1"].append((truth, case["ranking"], case["b1_fault"], None, 0))
            rows["B3"].append((truth, b3[incident], None, None, 0))
        for method in ("B2", "agent"):
            for run in panel[method]:
                trial = data[f"trials/{split}/{run}.json"]
                rows[method].append(scored_trial(labels[trial["id"]], trial))
        for method in ("B1", "B3", "B2", "agent"):
            print_scores(app, method, rows[method])


if __name__ == "__main__":
    print("Sample         Arm      N AC@1 AC@3 Joint   p50_s USD/run")
    initial_results()
    transfer_results()
