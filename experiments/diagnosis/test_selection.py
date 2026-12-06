import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.diagnosis import cheap, frontier, run
from mlsd_2026 import diagnosis_experiment as initial
from mlsd_2026.study_stage import study_stage


class SelectionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        (self.work / "panels").mkdir()

    def test_expansion_follows_non_solar_finalist(self):
        cfg = run.config("some/model", "agent", "medium", normalize=False)
        arms = cheap.expanded_arms({"new_clean_full": cfg, "old_route": {}})
        self.assertEqual(arms["new_rich"], cfg)
        self.assertEqual(arms["new_unresolved"]["model"], cfg["model"])
        self.assertEqual(arms["new_unresolved"]["effort"], "medium")
        self.assertFalse(arms["new_unresolved"]["normalize"])
        self.assertNotIn("solar_selective", arms)

    def test_paid_fallback_is_optional_when_only_free_model_is_eligible(self):
        run.save(self.work / "labels/dev.json", [])
        free = run.config("some/model:free", "economy")
        paid = run.config("some/model", "economy")
        bad = self.trial(1)
        bad["prediction"]["status"] = "over_limit"
        prior = {
            "cheap_screen": (
                {"free": free, "solar": paid},
                {"free": [self.trial(1, 0)], "solar": [bad]},
            ),
            "cheap_format": ({}, {}),
            "cheap_arch": ({}, {}),
        }
        for stage, expected in [("cheap_arch", "free_full"), ("cheap_confirm", "free")]:
            with (
                self.subTest(stage=stage),
                patch.object(cheap, "ROOT", self.work),
                patch.object(cheap, "prior", side_effect=prior.__getitem__),
                patch.object(cheap, "strong_finalist", return_value=("best", paid)),
                patch.object(cheap, "execute") as execute,
                patch.object(sys, "argv", ["experiment", stage]),
            ):
                cheap.main()
            self.assertIn(expected, execute.call_args.args[3])

    def test_shared_preprocessor_changes_invalidate_live_fingerprint(self):
        original = run.fingerprint()
        digest = run.source_digest

        def changed(path):
            return "changed" if path.name == "diagnosis_data.py" else digest(path)

        with patch.object(run, "source_digest", side_effect=changed):
            self.assertEqual(run.fingerprint()["telemetry"], "changed")
            with self.assertRaisesRegex(ValueError, "Implementation differs"):
                run.verify_sources({"sources": original}, run.fingerprint())

    def test_bridge_validation_keeps_actual_strong_finalist_and_repetitions(self):
        strong = run.config("alternative/model", "agent", "medium")
        run.save(
            self.work / "finalists.json",
            {
                "agents": {"first": {}, "other": strong},
                "metrics": {"first": [0, 1, 1, 0], "other": [1, 1, 1, 0]},
                "sources": run.fingerprint(),
            },
        )
        run.save(self.work / "labels/validation.json", [{"id": "i"}])
        trial = self.trial(1)
        with (
            patch.object(cheap, "ROOT", self.work),
            patch.object(frontier, "ROOT", self.work),
            patch.object(
                frontier,
                "prior",
                return_value=({"candidate": strong}, {"candidate": [trial]}),
            ),
            patch.object(frontier, "execute") as execute,
            patch.object(frontier, "_freeze") as freeze,
            patch.object(
                sys, "argv", ["experiment", "bridge_validation", "--test-repeats", "2"]
            ),
        ):
            frontier.main()
        self.assertEqual(execute.call_args.args[3]["strong_B2"], frontier.fixed(strong))
        freeze.assert_called_once_with(2)

    @staticmethod
    def trial(rep, cost=0.01):
        return {
            "id": "i",
            "rep": rep,
            "run": f"run{rep}",
            "prediction": {"status": "ok"},
            "score": {"ac1": 1, "joint": 1},
            "prices": {"prompt": str(cost), "completion": "0"},
            "usage": {
                "unknown": 0,
                "input_tokens": 1,
                "output_tokens": 0,
                "cost": cost,
                "reserved": 0,
            },
        }

    def test_freeze_records_selected_strong_name_and_mixed_matched_control(self):
        strong = run.config("other/strong", "agent", "medium")
        light = run.config("other/light", "economy", None)
        cfg = frontier.mixed(light, strong, "agreement")
        cheap_runs = [self.trial(i) for i in [1, 2, 3]]
        strong_runs = [self.trial(i, 0.02) for i in [1, 2, 3]]
        options = {"new_winner": (cfg, cheap_runs, cheap_runs)}
        run.save(self.work / "validation/i.json", {"ranking": ["service"]})
        run.save(self.work / "panel.json", [])
        run.save(self.work / "transfer/panel.json", [])
        with (
            patch.object(frontier, "ROOT", self.work),
            patch.object(
                frontier,
                "policies",
                return_value=(
                    options,
                    strong,
                    strong_runs,
                    [{"id": "i", "service": "service"}],
                ),
            ),
            patch.object(
                frontier, "strong_finalist", return_value=("other_winner", strong)
            ),
            patch.object(frontier.routes, "setup", return_value={}),
        ):
            frontier.freeze(2)
        selected = run.read(self.work / "frozen.json")
        self.assertEqual(selected, run.read(self.work / "cost-selection.json"))
        self.assertEqual(selected["winner"], "new_winner")
        self.assertEqual(selected["strong_name"], "other_winner")
        self.assertEqual(selected["repeats"], 2)
        self.assertEqual(selected["controls"]["B2"], frontier.fixed(cfg))
        self.assertEqual(
            selected["routing_scores_sha256"],
            run.sha((self.work / "routing_scores.csv").read_bytes()),
        )

    def test_live_entrypoints_cannot_replace_selection_after_test_start(self):
        (self.work / "panels/holdout-plan.json").write_text("{}")
        for marker in ["frozen.json", "cost-selection.json", "routing_scores.csv"]:
            (self.work / marker).write_text("unchanged")
        for module, stage in [
            (cheap, "cheap_validation"),
            (frontier, "bridge_validation"),
            (frontier, "freeze"),
            (run, "validation"),
        ]:
            with (
                self.subTest(stage=stage),
                patch.object(module, "ROOT", self.work),
                patch.object(sys, "argv", ["experiment", stage]),
                self.assertRaisesRegex(RuntimeError, "selection is locked"),
            ):
                module.main()
        with (
            patch.object(frontier, "ROOT", self.work),
            self.assertRaisesRegex(RuntimeError, "selection is locked"),
        ):
            frontier.freeze(1)
        for marker in ["frozen.json", "cost-selection.json", "routing_scores.csv"]:
            self.assertEqual((self.work / marker).read_text(), "unchanged")
        self.assertFalse((self.work / ".stage-lock.sqlite").exists())

    def test_lock_excludes_a_competing_evaluation_then_releases(self):
        with study_stage(self.work, "bridge_validation"):
            with self.assertRaisesRegex(RuntimeError, "Another stage"):
                with study_stage(self.work, "holdout"):
                    self.fail("An overlapping test started")
        with study_stage(self.work, "holdout"):
            (self.work / "panels/holdout-plan.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "selection is locked"):
            with study_stage(self.work, "freeze"):
                self.fail("A freeze replaced a running test")

    def test_first_series_rejects_repeated_validation_after_test(self):
        (self.work / "trials/test").mkdir(parents=True)
        with (
            patch.object(initial, "WORK", self.work),
            patch.object(sys, "argv", ["experiment", "--stage", "validation"]),
            patch.object(initial, "initialize") as initialize,
            self.assertRaisesRegex(RuntimeError, "selection is locked"),
        ):
            initial.main()
        initialize.assert_not_called()

    def test_incomplete_panel_cannot_resume_with_different_configuration(self):
        path = self.work / "panels/holdout-plan.json"
        path.write_text(json.dumps({"original": True}))
        with (
            patch.object(run, "ROOT", self.work),
            self.assertRaisesRegex(RuntimeError, "different parameters"),
        ):
            run.panel("holdout", "holdout", [], {}, {}, 1, 2, {})
        self.assertEqual(run.read(path), {"original": True})
