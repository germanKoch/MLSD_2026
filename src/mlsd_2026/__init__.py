import json


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def main() -> int:
    from .diagnosis_experiment import main as diagnose

    return diagnose()
