"""Canonicalize a ranked list without changing its first guess or evidence."""

import json


def normalize(body):
    if not isinstance(body, dict):
        return body
    obj = body.get("decision", body)
    if not isinstance(obj, dict) or not isinstance(obj.get("alternatives"), list):
        return body
    others = obj["alternatives"]
    if not all(isinstance(s, str) for s in others):
        return body
    obj["alternatives"] = list(
        dict.fromkeys(s for s in others if s != obj.get("service"))
    )
    return body


def normalized_chat(chat):
    def call(messages, **kwargs):
        response = chat(messages, **kwargs)
        content = response.get("content")
        if not isinstance(content, str):
            return response
        try:
            body = json.loads(content)
        except ValueError:
            return response
        return {**response, "content": json.dumps(normalize(body), ensure_ascii=False)}

    return call
