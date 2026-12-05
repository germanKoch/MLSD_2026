import unittest

from experiments.diagnosis.formatting import normalize


class RankedListTest(unittest.TestCase):
    def test_keeps_the_first_guess_and_distinct_order(self):
        report = {
            "service": "S01",
            "fault": "cpu",
            "evidence": ["M004"],
            "alternatives": ["S02", "S01", "S02", "S03"],
        }
        result = normalize({"decision": report})["decision"]
        self.assertEqual(
            result,
            {
                "service": "S01",
                "fault": "cpu",
                "evidence": ["M004"],
                "alternatives": ["S02", "S03"],
            },
        )

    def test_read_request_passes_unchanged(self):
        query = {"decision": {"read": "logs", "service": "S02"}}
        self.assertEqual(normalize(query), query)
