import hashlib
import json
import sqlite3
import tarfile
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from experiments.diagnosis.archive import export


class ArchiveTest(unittest.TestCase):
    def test_freeze_gate_and_terminal_reservations(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "work"
            work.mkdir()
            target = Path(folder) / "export.tar.gz"
            protocol = Path(folder) / "protocol.md"
            protocol.write_text("Test protocol")
            with self.assertRaisesRegex(ValueError, "frozen"):
                export(work, target, protocol)
            (work / "panels").mkdir()
            for f in ("frozen.json", "panels/holdout-plan.json", "panels/holdout.json"):
                (work / f).write_text("{}")
            with closing(sqlite3.connect(work / "api.sqlite")) as db, db:
                db.executescript("""
                    CREATE TABLE calls (hash TEXT, payload TEXT, status TEXT, actual INTEGER, reserved INTEGER);
                    CREATE TABLE budget(id INTEGER, prior INTEGER);
                    INSERT INTO budget VALUES(1, 1000);
                """)
                db.execute(
                    "INSERT INTO calls VALUES(?,?,?,?,?)",
                    (hashlib.sha256(b"{}").hexdigest(), "{}", "reserved", None, 250),
                )
            with patch(
                "experiments.diagnosis.archive.collect", return_value=(None, {}, 0, {})
            ):
                with self.assertRaisesRegex(ValueError, "Outstanding"):
                    export(work, target, protocol)
                self.assertFalse(target.exists())
                with closing(sqlite3.connect(work / "api.sqlite")) as db, db:
                    db.execute("UPDATE calls SET status='unknown'")
                with patch(
                    "experiments.diagnosis.archive.credentials", return_value=[]
                ):
                    export(work, target, protocol)
                with tarfile.open(target) as tar:
                    summary = json.load(tar.extractfile("archive_manifest.json"))
                    self.assertEqual(
                        summary["billing"]["count_by_status"], {"unknown": 1}
                    )
                    self.assertEqual(
                        summary["billing"]["unresolved_reserve_usd"], 250 / 1e9
                    )
                    for name, digest in summary["sha256"].items():
                        self.assertEqual(
                            hashlib.sha256(tar.extractfile(name).read()).hexdigest(),
                            digest,
                        )
            self.assertTrue(target.with_name(target.name + ".sha256").is_file())


if __name__ == "__main__":
    unittest.main()
