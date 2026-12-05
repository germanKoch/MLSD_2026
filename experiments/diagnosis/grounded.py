"""Constrain final report fields to the aliases and evidence shown in the trial."""

import json
import re

from mlsd_2026.diagnosis_agent import FAULTS


def presented_ids(messages):
    ids = set()
    for message in messages:
        role = message["role"]
        if role not in ("tool", "user"):
            continue
        try:
            body = json.loads(message["content"])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(body, dict):
            continue
        if role == "user":
            if body.get("source") not in (
                "overview",
                "metrics",
                "logs",
                "traces",
                "graph",
                "temporal",
                "consensus",
                "exclusive",
            ):
                continue
            body = body.get("data")
            if not isinstance(body, dict):
                continue
        if "error" in body:
            continue
        fields = body.get("columns", [])
        if "id" in fields:
            col = fields.index("id")
            ids.update(row[col] for row in body.get("rows", []) if len(row) > col)
        for service in body.get("ranking", []):
            for channel in service["channels"]:
                ids.add(channel["id"])
                ids.add(channel.get("profile_id"))
        for record in body.get("records", []):
            ids.add(record.get("id"))
    return sorted(
        x for x in ids if isinstance(x, str) and re.fullmatch(r"[MGLTVX][0-9]+", x)
    )


def wrap_chat(case, chat):
    services = list(case["services"])

    def wrapped(messages, tools=None):
        if tools is not None:
            return chat(messages, tools=tools)
        evidence = presented_ids(messages)
        fields = {
            "service": {"type": ["string", "null"], "enum": [*services, None]}
            if evidence
            else {"type": "null"},
            "fault": {"type": ["string", "null"], "enum": [*FAULTS, None]}
            if evidence
            else {"type": "null"},
            "alternatives": {
                "type": "array",
                "items": {"type": "string", "enum": services},
                "maxItems": 2,
            },
            "evidence": (
                {"type": "array", "items": {"type": "string", "enum": evidence}}
                if evidence
                else {"type": "array", "items": {"type": "string"}, "maxItems": 0}
            ),
            "explanation": {"type": "string"},
            "checks": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 3,
            },
        }
        schema = {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "diagnosis", "strict": True, "schema": schema},
        }
        return chat(messages, tools=None, response_format=response_format)

    return wrapped
