"""Keep independently supplied ratings separate from the published AI review."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import diagnosis_blind as blind


class BlindRatingsTest(unittest.TestCase):
    def test_require_complete_attested_human_scores_before_export(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            reports = {
                name: {
                    "service": None,
                    "fault": None,
                    "explanation": "",
                    "checks": [],
                    "observations": [],
                }
                for name in ("A", "B")
            }
            key = {
                name: {"case": name, "method": method, "joint": False}
                for name, method in zip(reports, blind.METHODS, strict=True)
            }
            packets = work / "blind_packets.json"
            blind.save(packets, reports)
            scores = {
                "evaluator": "test fixture",
                "reviewed_blind_by_human": False,
                "packet_sha256": hashlib.sha256(packets.read_bytes()).hexdigest(),
                "scores": {
                    name: {"grade": "нет отчёта", "reason": "Пусто."}
                    for name in reports
                },
            }
            path, out = work / "ratings.json", work / "human.md"
            with patch.object(blind, "build_packets", return_value=(reports, key)):
                blind.save(path, scores)
                with self.assertRaisesRegex(ValueError, "keep human ratings separate"):
                    blind.export(work, path, out)
                with self.assertRaisesRegex(ValueError, "confirm"):
                    blind.export(work, path, out, human=True)
                self.assertFalse(out.exists())

                scores["reviewed_blind_by_human"] = True
                blind.save(path, scores)
                blind.export(work, path, out, human=True)
                self.assertTrue(out.read_text().startswith("# Ручная оценка"))
                scores["scores"].pop("B")
                blind.save(path, scores)
                with self.assertRaisesRegex(ValueError, "every packet"):
                    blind.export(work, path, out, human=True)
