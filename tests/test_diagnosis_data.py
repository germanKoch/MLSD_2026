"""Check the boundary between offline telemetry and model-visible evidence."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from mlsd_2026.diagnosis_data import case_evidence, completed_spans


class EvidenceBoundaryTest(unittest.TestCase):
    def test_span_must_finish_in_the_same_window(self):
        spans = pd.DataFrame(
            {"startTime": [-2, -2, -2, 0, 0], "duration": [1, 2, 3, 5, 300_000_000]}
        )
        kept = completed_spans(spans, 0)
        self.assertEqual(list(kept.index), [0, 3])
        self.assertEqual(list(kept.period), ["before", "after"])

    def test_excludes_future_values_and_sanitizes_strings(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            pd.DataFrame(
                {
                    "time": [700, 999, 1000, 1299, 1300],
                    "frontend_cpu": [1, 2, 7, 7, 1e12],
                    "frontend_mem": [10, 10, 12, 12, 1e12],
                }
            ).to_parquet(folder / "metrics.parquet")
            pd.DataFrame(
                {
                    "timestamp": [700, 1000, 1000, 1300],
                    "container_name": ["frontend"] * 4,
                    "message": [
                        "request started",
                        "error: secret-user-id",
                        "fault injector",
                        "timeout",
                    ],
                }
            ).to_parquet(folder / "logs.parquet")
            spans = pd.DataFrame(
                {
                    "startTime": [800_000_000, 900_000_000, 1299_000_000],
                    "duration": [10_000, 20_000, 3_000_000],
                    "serviceName": ["frontendservice", "cartservice", "cartservice"],
                    "operationName": [
                        "frontend",
                        "secret-user-id",
                        "secret-future-operation",
                    ],
                    "statusCode": [0, None, 2],
                    "traceID": ["a", "a", "a"],
                    "spanID": ["s1", "s2", "s3"],
                    "parentSpanID": [None, "s1", "s1"],
                }
            )
            spans.to_parquet(folder / "traces.parquet")
            evidence = case_evidence(folder, "ob-123", 1000)

        metrics = {row["metric"]: row for row in evidence["metrics"]}
        self.assertEqual(metrics["cpu"]["after"], 7)
        self.assertEqual(metrics["cpu"]["n_after"], 2)
        self.assertIsNone(metrics["mem"]["score"])
        self.assertEqual(evidence["ranking"][0], "frontend")
        self.assertEqual(evidence["window"]["traces"]["rows"], 2)
        self.assertEqual(len(evidence["graph"]), 1)
        self.assertEqual(evidence["graph"][0]["before"], 1)
        self.assertEqual(sum(r["after"] for r in evidence["logs"]), 1)
        self.assertNotIn("secret", json.dumps(evidence))
        self.assertNotIn("injector", json.dumps(evidence))
