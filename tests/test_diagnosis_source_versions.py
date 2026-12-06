import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mlsd_2026.source_versions import source_digest, verify_published


class SourceVersionsTest(unittest.TestCase):
    def test_published_replay_checks_files_and_recorded_source_version(self):
        frozen = b'{"version":"at-publication"}'
        digest = hashlib.sha256(frozen).hexdigest()
        tree = hashlib.sha256(f"{digest}  frozen.json\n".encode()).hexdigest()
        spec = {"tree_sha256": tree, "version": "at-publication"}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "mlsd_2026.source_versions.publication", return_value={"initial": spec}
            ),
        ):
            work = Path(folder)
            (work / "frozen.json").write_bytes(frozen)
            self.assertEqual(verify_published(work, "initial"), spec)
            spec["version"] = "different-source"
            with self.assertRaisesRegex(ValueError, "source revision"):
                verify_published(work, "initial")
            spec["version"] = "at-publication"
            (work / "unexpected.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "published archive"):
                verify_published(work, "initial")
            (work / "unexpected.json").unlink()
            (work / "frozen.json").write_bytes(frozen + b"\n")
            with self.assertRaisesRegex(ValueError, "published archive"):
                verify_published(work, "initial")

    def test_versioned_source_accepts_only_exact_renamed_bytes(self):
        raw = b"from module_b import run\n"
        renamed = hashlib.sha256(raw).hexdigest()
        recorded = hashlib.sha256(b"from module_a import run\n").hexdigest()
        versions = {"diagnosis/agent.py": {"renamed": renamed, "recorded": recorded}}
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("mlsd_2026.source_versions._renamed_sources", return_value=versions),
        ):
            root = Path(temporary)
            target = root / "diagnosis" / "agent.py"
            target.parent.mkdir()
            target.write_bytes(raw)
            self.assertEqual(source_digest(target), recorded)

            target.write_bytes(raw + b"\n")
            self.assertEqual(
                source_digest(target), hashlib.sha256(raw + b"\n").hexdigest()
            )
            other = root / "agent.py"
            other.write_bytes(raw)
            self.assertEqual(source_digest(other), hashlib.sha256(raw).hexdigest())
