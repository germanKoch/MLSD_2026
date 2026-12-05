"""Choose the model before any paid request, using the current case only."""

from .agent import consensus
from .economy import local_diagnosis, snapshot


def choose(case, rule):
    """True selects the cheap model; weak or unavailable evidence uses Terra."""
    if rule not in {"agreement", "resource"}:
        raise ValueError("Unknown routing rule")
    ranking = case.get("ranking") or []
    if not ranking or not case.get("metrics"):
        return False
    if not any(
        r["service"] == ranking[0] and (r.get("score") or 0) > 0
        for r in case["metrics"]
    ):
        return False
    if rule == "agreement":
        fusion = consensus(case)
        return bool(
            fusion and fusion[0]["score"] > 0 and ranking[0] == fusion[0]["service"]
        )
    _, rows, fusion = snapshot(case)
    return bool(
        fusion and fusion[0]["score"] > 0 and local_diagnosis(rows, fusion, ranking)
    )
