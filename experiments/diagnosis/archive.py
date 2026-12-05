"""Export finished panels and their consistent SQLite journal for offline replay."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.diagnosis.report import collect

DOCS = Path("docs/incident-diagnosis/agent_v2")
FOLDERS = {
    "dev",
    "validation",
    "holdout",
    "labels",
    "trials",
    "panels",
    "exclusive",
    "provenance",
    "control_checks",
    "checks",
    "logs",
    "checkpoints",
    "transfer",
    "single",
    "local",
}
FORMATS = {".json", ".jsonl", ".log", ".csv", ".md", ".txt", ".sha256"}


def credentials():
    # The token is used only to reject an unsafe export. Never log its contents.
    values = [os.getenv(k, "") for k in ("OPENROUTER_KEY", "OPENROUTER_API_KEY")]
    path = Path(".env")
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, raw = line.partition("=")
            if re.search(r"KEY|SECRET|PASSWORD|TOKEN", key, re.I):
                values.append(raw.strip().strip("'").strip('"'))
    return [v.encode() for v in values if len(v) > 7]


def file_set(work):
    files = {}
    for path in sorted(work.rglob("*")):
        rel = path.relative_to(work)
        if len(rel.parts) > 1 and rel.parts[0] not in FOLDERS:
            continue
        if not path.is_file() or path.suffix not in FORMATS:
            continue
        if (
            path.is_symlink()
            or rel.name.startswith(".")
            or any(p.startswith(".") for p in rel.parts)
        ):
            raise ValueError("Unsafe file in evidence set")
        files[rel.as_posix()] = path
    return files


def check_finished(work):
    for name in ("frozen.json", "panels/holdout-plan.json", "panels/holdout.json"):
        if not (work / name).is_file():
            raise ValueError("Final holdout must be frozen and completed before export")
    for plan in (work / "panels").glob("*-plan.json"):
        if not plan.with_name(plan.name.replace("-plan.json", ".json")).is_file():
            raise ValueError("Unfinished panel: " + plan.name)
    # Reuse the scorer: case membership, configuration, request costs, hashes
    # and scoring must agree for every arm/rep before the archive can be released.
    _, calls, _, frozen = collect(work, "holdout")
    if frozen and "secondary_panel" in frozen:
        # Verify that the offline router comparisons reference the actual paid
        # validation trajectories, including shared trials reused by different rules.
        for name in ("bridge_dev", "bridge_validation"):
            if not (work / "panels" / (name + ".json")).is_file():
                raise ValueError("Missing completed routing panel: " + name)
        with (work / "routing_scores.csv").open() as stream:
            routes = list(csv.DictReader(stream))
        if frozen["winner"] not in {row["policy"] for row in routes}:
            raise ValueError("Selected policy is absent from routing scores")
        available = {p.stem for p in (work / "trials/validation").glob("*.json")}
        for row in routes:
            for column in ("paid_trial_ids", "paired_B2_ids"):
                refs = row[column].split()
                if not refs or not set(refs) <= available:
                    raise ValueError(
                        "Routing scores reference missing validation trials"
                    )
    if (work / "transfer").is_dir():
        from experiments.diagnosis.report import form_row
        from experiments.diagnosis.transfer import publish

        # Check the independent transfer's exact set of case/rep pairs and
        # reconcile its charges, evidence and predictions from the raw journal.
        base = work / "transfer"
        truth = {r["id"]: r for r in json.loads((base / "labels.json").read_bytes())}
        plan = json.loads((work / "panels/transfer-plan.json").read_bytes())
        complete = json.loads((work / "panels/transfer.json").read_bytes())
        expected = {(k, n) for k in truth for n in range(1, frozen["repeats"] + 1)}
        if set(plan["arms"]) != set(complete):
            raise ValueError("Missing transfer arms")
        for arm, refs in complete.items():
            seen = set()
            for key in refs:
                trial = json.loads(
                    (work / "trials/transfer" / (key + ".json")).read_bytes()
                )
                incident = trial["id"]
                if trial["config"] != plan["arms"][arm] or trial["run"] != key:
                    raise ValueError("Transfer configuration or trial ID differs")
                form_row(
                    trial, truth[incident], base / "cases" / (incident + ".json"), calls
                )
                seen.add((incident, trial["rep"]))
            if seen != expected or len(refs) != len(expected):
                raise ValueError("Incomplete transfer repetitions")
        with TemporaryDirectory() as check:
            publish(work, Path(check))
    if (work / "local/protocol.json").is_file():
        from experiments.diagnosis.local_report import report

        with TemporaryDirectory() as check:
            report(work, Path(check) / "local.md")


def journal_snapshot(work, dest):
    uri = (work / "api.sqlite").resolve().as_uri() + "?mode=ro"
    with (
        closing(sqlite3.connect(uri, uri=True)) as src,
        closing(sqlite3.connect(dest)) as db,
    ):
        src.backup(db)
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        if db.execute("SELECT count(*) FROM calls WHERE status='reserved'").fetchone()[
            0
        ]:
            raise ValueError("Outstanding API calls in journal")
        for digest, payload, status, actual, reserved in db.execute(
            "SELECT hash,payload,status,actual,reserved FROM calls"
        ):
            if hashlib.sha256(payload.encode()).hexdigest() != digest:
                raise ValueError("Saved API request does not match its digest")
            if status not in ("charged", "unknown", "billing_mismatch") or reserved < 0:
                raise ValueError("Unrecognized billing record")
            if (status == "unknown") != (actual is None):
                raise ValueError("Inconsistent terminal billing record")
        counts = dict(db.execute("SELECT status,count(*) FROM calls GROUP BY status"))
        charged, reserved = db.execute(
            "SELECT coalesce(sum(actual),0),coalesce(sum(CASE WHEN actual IS NULL THEN reserved END),0) FROM calls"
        ).fetchone()
        prior = db.execute("SELECT prior FROM budget WHERE id=1").fetchone()[0]
        db.execute("VACUUM")
    return {
        "count_by_status": counts,
        "prior_usd": prior / 1e9,
        "actual_usd": charged / 1e9,
        "unresolved_reserve_usd": reserved / 1e9,
        "total_upper_usd": (prior + charged + reserved) / 1e9,
    }


def add(archive, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    archive.addfile(member, io.BytesIO(data))


def export(work, target, protocol):
    # Never read labels, windows or logs of the holdout before both gates exist.
    if (
        not (work / "frozen.json").exists()
        or not (work / "panels/holdout.json").exists()
    ):
        raise ValueError("Final holdout must be frozen and completed before export")
    if (work / "transfer").is_dir() and not (work / "panels/transfer.json").is_file():
        raise ValueError("The registered transfer panel must finish before export")
    target.parent.mkdir(parents=True, exist_ok=True)
    secrets = credentials()
    uri = (work / "api.sqlite").resolve().as_uri() + "?mode=rw"
    with (
        TemporaryDirectory(dir=target.parent) as folder,
        closing(sqlite3.connect(uri, uri=True, timeout=10)) as lock,
    ):
        lock.execute("BEGIN IMMEDIATE")
        db = Path(folder) / "api.sqlite"
        billing = journal_snapshot(work, db)
        check_finished(work)
        files = file_set(work) | {"api.sqlite": db, "protocol.md": protocol}
        digests = {}
        tmp = Path(folder) / "evidence.tar.gz"
        with (
            tmp.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipfile,
            tarfile.open(
                mode="w|", fileobj=zipfile, format=tarfile.USTAR_FORMAT
            ) as archive,
        ):
            for name, path in sorted(files.items()):
                data = path.read_bytes()
                if any(secret in data for secret in secrets) or re.search(
                    rb"sk-or-v[0-9]+-[a-zA-Z0-9]{12,}|Bearer [a-zA-Z0-9_.-]{24,}", data
                ):
                    raise ValueError("Credential pattern detected in " + name)
                digests[name] = hashlib.sha256(data).hexdigest()
                add(archive, name, data)
            summary = {"sha256": digests, "billing": billing}
            add(
                archive,
                "archive_manifest.json",
                (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode(),
            )
        with tmp.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        checksum = Path(folder) / "digest"
        checksum.write_text(digest + "  " + target.name + "\n")
        tmp.replace(target)
        checksum.replace(target.with_name(target.name + ".sha256"))
    return digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("runs/diagnosis"))
    p.add_argument("--out", type=Path, default=DOCS / "evidence.tar.gz")
    p.add_argument("--protocol", type=Path, default=DOCS / "protocol.md")
    a = p.parse_args()
    print(a.out, export(a.work, a.out, a.protocol))
