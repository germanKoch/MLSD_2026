"""Run the frozen cost-selected agent on one prepared incident, without truth labels."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from experiments.diagnosis import api, cheap_routes
from experiments.diagnosis.run import ROOT, diagnose, read, resolve, save, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path, help="Prepared case JSON with neutral aliases")
    p.add_argument(
        "--config",
        type=Path,
        default=Path("docs/incident-diagnosis/agent_v2/selected.json"),
    )
    p.add_argument(
        "--sidecar",
        type=Path,
        help="Exclusive-time JSON if used by the frozen configuration",
    )
    opts = p.parse_args()
    frozen = read(opts.config)
    cfg = frozen["agent"]
    case = read(opts.case)
    cfg, route = resolve(case, cfg)
    if cfg.get("exclusive") and not opts.sidecar:
        p.error("The selected route requires --sidecar")
    sidecar = read(opts.sidecar) if opts.sidecar else None
    spec = cheap_routes.setup([cfg["model"]])[cfg["model"]]
    run = "single-" + uuid4().hex
    chat = api.Chat(run, cfg["model"], spec, cfg["effort"], cfg.get("max_tokens", 1800))
    report, usage = diagnose(case, cfg, chat, sidecar)
    path = ROOT / "single" / (run + ".json")
    save(
        path,
        {
            "config": cfg,
            "route": route,
            "run": run,
            "input": sha(opts.case.read_bytes()),
            "prediction": report,
            "usage": usage,
        },
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("tool_trace", "raw_report")},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(
        f"Full trace: {path} | API calls: {usage['requests']} | USD: {usage['cost']:.7f}"
    )


if __name__ == "__main__":
    main()
