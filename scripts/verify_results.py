"""Rebuild both published experiment reports in a temporary directory, without an API."""

import filecmp
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from mlsd_2026.source_versions import publication

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/incident-diagnosis"


def unpack(archive, work, series):
    expected, name = archive.with_name(archive.name + ".sha256").read_text().split()
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        name != archive.name
        or actual != expected
        or actual != publication()[series]["archive_sha256"]
    ):
        raise SystemExit(f"Archive checksum mismatch: {archive}")
    with tarfile.open(archive, "r:gz") as stream:
        stream.extractall(work, filter="data")


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def compare(published, rebuilt):
    if not filecmp.cmp(published, rebuilt, shallow=False):
        raise SystemExit(f"Mismatch: {published}")
    print(f"OK  {published.relative_to(ROOT)}", flush=True)


def main():
    with TemporaryDirectory() as tmp:
        initial = Path(tmp) / "initial"
        report = initial / "report"
        unpack(DOCS / "experiment.tar.gz", initial, "initial")
        compare(DOCS / "human-review/packets.json", initial / "blind_packets.json")
        run(
            "scripts/diagnosis_report.py",
            "--published",
            "--work",
            initial,
            "--out",
            report,
        )
        blind = "scripts/diagnosis_blind.py"
        run(
            blind,
            "--work",
            initial,
            "--scores",
            initial / "blind_scores.json",
            "--out",
            report / "explanations.md",
        )
        for name in ("results.md", "trials.csv", "explanations.md"):
            compare(DOCS / name, report / name)

        final = Path(tmp) / "transfer"
        report = final / "report"
        published = DOCS / "agent_v2"
        unpack(published / "evidence.tar.gz", final, "final")
        compare(published / "selected.json", final / "frozen.json")
        module = "experiments.diagnosis"
        run("-m", f"{module}.report", "--published", "--work", final, "--out", report)
        run(
            "-m",
            f"{module}.cost_report",
            "--published",
            "--work",
            final,
            "--out",
            report / "costs.md",
        )
        run(
            "-m",
            f"{module}.transfer",
            "--report-only",
            "--published",
            "--work",
            final,
            "--out",
            report,
        )
        run(
            "-m",
            f"{module}.local_report",
            "--published",
            "--work",
            final,
            "--out",
            report / "local.md",
        )
        for name in (
            "results.md",
            "trials.csv",
            "costs.md",
            "transfer.md",
            "transfer.csv",
            "local.md",
        ):
            compare(published / name, report / name)


if __name__ == "__main__":
    main()
