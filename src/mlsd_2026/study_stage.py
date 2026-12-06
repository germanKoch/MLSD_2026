"""Serialize selections and test runs in one experiment directory."""

import sqlite3
from contextlib import closing, contextmanager


def check_stage(work, stage):
    panels = work / "panels"
    started = any(
        (panels / name).exists()
        for name in (
            "holdout-plan.json",
            "holdout.json",
            "transfer-plan.json",
            "transfer.json",
        )
    )
    if stage not in ("holdout", "transfer", "test") and (
        started or (work / "trials/test").exists()
    ):
        raise RuntimeError("Test evaluation already started; selection is locked")
    if stage in ("holdout", "transfer") and (panels / f"{stage}.json").exists():
        raise RuntimeError(f"The {stage} panel has already finished")


@contextmanager
def study_stage(work, stage):
    check_stage(work, stage)
    with closing(sqlite3.connect(work / ".stage-lock.sqlite", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            raise RuntimeError("Another stage is running in this experiment") from exc
        check_stage(work, stage)
        yield
