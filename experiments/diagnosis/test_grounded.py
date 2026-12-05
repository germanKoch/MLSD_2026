import json
import unittest

from experiments.diagnosis.grounded import presented_ids, wrap_chat


def msg(role, body):
    return {"role": role, "content": json.dumps(body)}


class GroundedTest(unittest.TestCase):
    def test_only_dispatched_rows_are_allowed(self):
        shown = [
            msg("assistant", {"records": [{"id": "M99"}]}),
            msg(
                "user",
                {
                    "source": "library",
                    "data": {"notes": [{"id": "K01", "text": "M77"}]},
                },
            ),
            msg(
                "user",
                {
                    "source": "metrics",
                    "data": {"columns": ["metric", "id"], "rows": [["M55", "M01"]]},
                },
            ),
            msg(
                "tool",
                {
                    "ranking": [
                        {
                            "service": "S01",
                            "channels": [{"id": "M02", "profile_id": "V02"}],
                        }
                    ]
                },
            ),
            msg("user", {"source": "exclusive", "data": {"records": [{"id": "X002"}]}}),
            msg(
                "tool", {"columns": ["id"], "rows": [["M98"]], "error": "not displayed"}
            ),
        ]
        self.assertEqual(presented_ids(shown), ["M01", "M02", "V02", "X002"])
        seen = []

        def chat(messages, **kwargs):
            seen.append(kwargs)
            return {"content": "verbatim"}

        wrapped = wrap_chat({"services": ["S01", "S02"]}, chat)
        wrapped(shown, tools=[{"type": "function"}])
        self.assertNotIn("response_format", seen[-1])
        self.assertEqual(wrapped(shown), {"content": "verbatim"})
        fields = seen[-1]["response_format"]["json_schema"]["schema"]["properties"]
        self.assertEqual(fields["service"]["enum"], ["S01", "S02", None])
        self.assertEqual(
            fields["evidence"]["items"]["enum"], ["M01", "M02", "V02", "X002"]
        )
        self.assertEqual(fields["checks"]["minItems"], 1)
        self.assertEqual(fields["checks"]["maxItems"], 3)
        self.assertEqual(fields["alternatives"]["maxItems"], 2)
        wrapped([])
        fields = seen[-1]["response_format"]["json_schema"]["schema"]["properties"]
        self.assertEqual(fields["service"], {"type": "null"})
        self.assertEqual(fields["evidence"]["maxItems"], 0)


if __name__ == "__main__":
    unittest.main()
