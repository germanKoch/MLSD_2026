import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from exclusive import exclusive_duration
from exclusive import extract as exclusive_case

from data import extract as anonymized_case
from data import v1


class ExclusiveDurationTest(unittest.TestCase):
    def test_complete_spans_and_links_stay_in_one_half_window(self):
        signal = 1000
        half = 300_000_000
        rows = [
            # ID, parent, service, start relative to alarm (us), duration (us).
            ("before", None, "frontend", -5, 4),
            ("left", None, "frontend", -half, 0),
            ("after", "before", "cartservice", 0, 4),
            ("child", "after", "frontend", 1, 1),
            ("zero", None, "frontend", 0, 0),
            ("last", None, "frontend", half - 1, 0),
            ("ends_at_alarm", "before", "cartservice", -6, 6),
            ("crosses_alarm", None, "cartservice", -3, 7),
            ("enters_window", None, "frontend", -half - 1, 5),
            ("covers_window", None, "frontend", -half - 1, 2 * half + 2),
            ("ends_at_cutoff", None, "frontend", half - 3, 3),
            ("starts_at_cutoff", None, "frontend", half, 0),
            ("ends_after_cutoff", None, "frontend", half - 1, 2),
            ("negative", None, "frontend", 0, -1),
        ]
        spans = pd.DataFrame(
            rows,
            columns=["spanID", "parentSpanID", "serviceName", "offset", "duration"],
        )
        spans["startTime"] = signal * 1_000_000 + spans.pop("offset")
        spans["traceID"] = "one"
        spans["operationName"] = "GetCart"
        spans["statusCode"] = [0] * 6 + [2] * 8
        self.assertEqual(
            list(v1.completed_spans(spans, signal).spanID), [r[0] for r in rows[:6]]
        )
        relative = spans.assign(
            second=(spans.startTime - signal * 1_000_000) / 1_000_000
        )
        records, _, _ = v1.summarize_traces(relative)
        self.assertEqual(sum(r["n_before"] + r["n_after"] for r in records), 6)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "case"
            folder.mkdir()
            (folder / "inject_time.txt").write_text(str(signal))
            pd.DataFrame(
                {"time": [999, 1000], "frontend_cpu": [1, 2], "cartservice_cpu": [3, 4]}
            ).to_parquet(folder / "metrics.parquet")
            pd.DataFrame(
                {"timestamp": [999], "container_name": ["frontend"], "message": ["ok"]}
            ).to_parquet(folder / "logs.parquet")
            spans.to_parquet(folder / "traces.parquet")
            initial = v1.case_evidence(folder, "id", signal)
            anon, names = anonymized_case(folder, "id")
            with patch("exclusive.RAW", Path(tmp)):
                own = exclusive_case(
                    SimpleNamespace(case="case", id="id", inject_time=signal)
                )

        for case in (initial, anon):
            self.assertEqual(case["window"]["traces"]["rows"], 6)
            self.assertEqual(case["window"]["unresolved_parent_links"], 1)
            self.assertEqual(
                [(r["before"], r["after"]) for r in case["graph"]], [(0, 1)]
            )
            self.assertEqual(sum(r["n_before"] for r in case["traces"]), 2)
            self.assertEqual(sum(r["n_after"] for r in case["traces"]), 4)
            self.assertEqual(sum(r["errors_after"] for r in case["traces"]), 0)
        coverage = own["coverage"]["after"]
        self.assertEqual(
            (
                coverage["spans"],
                coverage["parent_refs"],
                coverage["matched_parent_refs"],
            ),
            (4, 2, 1),
        )
        cart = next(
            r
            for r in own["records"]
            if r["service"] == names["cartservice"] and r["operation"] is None
        )
        self.assertEqual((cart["n_before"], cart["p95_ms_after"]), (0, 0.003))

    def test_direct_children_overlap_clip_and_duplicate(self):
        frame = pd.DataFrame(
            [
                ("A", "parent", "0", 0, 100_000),
                ("A", "left", "parent", -10_000, 50_000),
                ("A", "mid", "parent", 20_000, 30_000),
                ("A", "mid", "parent", 20_000, 30_000),
                ("A", "right", "parent", 70_000, 40_000),
                ("A", "nested", "left", 0, 10_000),
                ("B", "parent", None, 0, 2_000),
                ("B", "orphan", "absent", 0, 1_000),
            ],
            columns=["traceID", "spanID", "parentSpanID", "startTime", "duration"],
        )
        out = exclusive_duration(frame).set_index(["traceID", "spanID"])
        # Union in parent: [0,50] and [70,100] ms, child of child excluded.
        self.assertEqual(out.at[("A", "parent"), "self_ms"], 20)
        self.assertEqual(out.at[("A", "left"), "self_ms"], 40)
        self.assertEqual(out.at[("B", "parent"), "self_ms"], 2)
        self.assertFalse(out.at[("B", "orphan"), "matched_parent"])
        self.assertEqual(len(out), 7)
        self.assertEqual(out.matched_parent.sum(), 4)


if __name__ == "__main__":
    unittest.main()
