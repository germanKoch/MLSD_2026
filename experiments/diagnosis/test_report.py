import tempfile
import unittest
from pathlib import Path

import pandas as pd

from experiments.diagnosis.report import boot, collect, routed_validation


class ReportTest(unittest.TestCase):
    def test_holdout_requires_completed_panel_before_any_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "frozen.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "completed evaluation"):
                collect(work, "holdout")

    def test_bootstrap_keeps_repetitions_together_and_missing_fault_unscored(self):
        pairs = pd.DataFrame(
            {
                "group_a": ["first"] * 3 + ["second"] * 3,
                "ac1_a": [1, 1, 1, 0, 0, 0],
                "ac1_b": [0, 0, 0, 1, 1, 1],
                "joint_a": [0] * 6,
                "joint_b": [float("nan")] * 6,
            }
        )
        result = boot(pairs, ["ac1", "joint"])
        self.assertEqual(result["ac1"], (0, -1, 1))
        self.assertTrue(all(pd.isna(value) for value in result["joint"]))

    def test_policy_replay_rejects_swapped_routes_at_equal_aggregate_quality(self):
        rows = [
            dict(
                run=f"{arm}{n}",
                model="router",
                effective_model=model,
                id="a",
                rep=n,
                ac1=1,
                joint=0,
            )
            for arm, routes in [("p", ["c", "s", "s"]), ("b", ["c", "s", "s"])]
            for n, model in enumerate(routes, 1)
        ]
        valid = pd.DataFrame(rows)
        policy = dict(
            policy="test",
            paid_trial_ids="p1 p2 p3",
            paired_B2_ids="b1 b2 b3",
            passed_quality=True,
            also_matches_baselines=True,
            ac1=1,
            b2_ac1=1,
            joint=0,
            mean_usd_list=0.001,
        )
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            pd.DataFrame([policy]).to_csv(work / "routing_scores.csv", index=False)
            self.assertIn("test", routed_validation(work, valid, None)[1])
            valid.loc[valid.run == "b1", "effective_model"] = "s"
            valid.loc[valid.run == "b2", "effective_model"] = "c"
            with self.assertRaisesRegex(ValueError, "source trials"):
                routed_validation(work, valid, None)
