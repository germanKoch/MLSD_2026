import argparse
from pathlib import Path
from typing import get_args

from .diagnosis.models import Method
from .diagnosis.service import diagnose
from .storage import report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose one prepared incident.")
    parser.add_argument("case", type=Path)
    parser.add_argument("--method", required=True, choices=get_args(Method))
    args = parser.parse_args()
    report = diagnose(args.case, args.method)
    print(report_path(report.run))
    return int(report.prediction.status in {"error", "over_limit"})


if __name__ == "__main__":
    raise SystemExit(main())
