import unittest

import pandas as pd
from exclusive import exclusive_duration


class ExclusiveDurationTest(unittest.TestCase):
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
