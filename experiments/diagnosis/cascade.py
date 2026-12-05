"""Choose a grounded diagnostic route before spending any API tokens."""

from mlsd_2026.diagnosis_agent import _report

from . import agent, economy
from .grounded import wrap_chat


def run(case, config, chat):
    view, rows, fusion = economy.snapshot(case)
    b1 = case["ranking"]
    by_shift = b1[0] if b1 else None
    by_peers = fusion[0]["service"] if fusion else None
    # A catalogue fallback without a measured change cannot establish agreement.
    measured = any(
        r["service"] == by_shift and (r.get("score") or 0) > 0 for r in case["metrics"]
    )
    agree = bool(
        measured and fusion and fusion[0]["score"] > 0 and by_shift == by_peers
    )
    supported = economy.local_diagnosis(rows, fusion, b1) if agree else None
    full_if_unresolved = config.get("always_full_on_unresolved", False)
    allow_local = config.get("early_exit", False) or full_if_unresolved
    gate = {
        "first_by_shift": by_shift,
        "measurable_shift": measured,
        "first_by_peers": by_peers,
        "agree": agree,
        "resource_verified": bool(supported),
        "resource_evidence": supported["evidence"] if supported else [],
        "allow_local": allow_local,
        "full_if_unresolved": full_if_unresolved,
    }
    if allow_local and supported:
        route = "local_agreement"
        ids = [r["id"] for r in rows]
        result = _report(agent.encode(supported), case["services"], set(ids))
        result.update(
            tool_trace=[
                {"tool": "overview", "arguments": {}, "ids": ids, "observation": view}
            ],
            tool_calls=1,
            model_calls=0,
            raw_report=None,
        )
    elif agree and not full_if_unresolved:
        route = "compact_one"
        result = economy.run(
            case, {**config, "one_shot": True, "early_exit": False}, chat
        )
    else:
        route = "full_fusion"
        cfg = {
            **config,
            "method": "agent",
            "overview": True,
            "temporal": True,
            "consensus": True,
        }
        result = agent.run(case, cfg, wrap_chat(case, chat))
        # This local decision was not shown to the LLM; it supplies no additional
        # allowable evidence IDs to the citation scorer.
        result["tool_trace"].insert(
            0,
            {
                "tool": "routing_check",
                "arguments": {},
                "ids": [],
                "local_only": True,
                "observation": view,
            },
        )
        result["tool_calls"] = len(result["tool_trace"])
    result["local_route"] = route
    result["decisions"] = [
        {"routing_check": gate, "route": route},
        *result.get("decisions", []),
    ]
    return result
