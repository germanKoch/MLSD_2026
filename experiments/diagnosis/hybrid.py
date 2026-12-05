"""H8: localize statistically, then investigate that candidate with the LLM."""

from mlsd_2026.diagnosis_agent import _empty

from .agent import consensus, encode
from .agent import run as investigate


def run(case, config, chat):
    ranking = consensus(case)
    if not ranking:
        return {
            **_empty("abstain"),
            "explanation": "No comparable measurements for localization.",
            "localizer": None,
            "tool_trace": [],
            "tool_calls": 0,
            "model_calls": 0,
            "raw_report": None,
        }
    proposed = ranking[0]["service"]
    scope = {
        "proposed_service": proposed,
        "task": (
            "Investigate the proposed service with the available tools. "
            "Report it and the fault if supported, citing a measurement from your investigation. "
            "Otherwise abstain."
        ),
    }

    def scoped_chat(messages, tools=None):
        # The candidate is fixed before the first request and stays in the stored transcript.
        scoped = [
            *messages[:2],
            {"role": "user", "content": encode(scope)},
            *messages[2:],
        ]
        return chat(scoped, tools=tools)

    result = investigate(
        case, {**config, "method": "agent", "consensus": True}, scoped_chat
    )
    result["localizer"] = proposed
    # A successful verification needs a cited, newly requested instrument reading
    # at this service. Seeing the localizer's original ranking alone is insufficient.
    verified = set()
    for step in result["tool_trace"]:
        if step["tool"] not in ("metrics", "temporal", "logs", "traces", "graph"):
            continue
        observation = step["observation"]
        fields = observation.get("columns", [])
        for values in observation.get("rows", []):
            row = dict(zip(fields, values, strict=True))
            if proposed in (row.get("service"), row.get("peer")):
                verified.add(row["id"])
    result["candidate_evidence"] = sorted(verified.intersection(result["evidence"]))
    if result["status"] == "ok" and (
        result["service"] != proposed or not result["candidate_evidence"]
    ):
        result["status"] = "partial"
        result["error"] = "Candidate verification failed"
    return result
