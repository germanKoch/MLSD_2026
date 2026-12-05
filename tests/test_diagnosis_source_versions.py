import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mlsd_2026.source_versions import source_digest


class SourceVersionsTest(unittest.TestCase):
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
