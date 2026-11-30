"""Dispatch paper experiments while preserving the original module environments."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent / "experiments"
COMMANDS = {
    "compare": "models/run_all.py",
    "evaluate": "models/evaluate.py",
    "historical": "historical/run_all.py",
    "baselines": "audits/stage3/run_stage3.py",
    "training-seeds": "audits/stage4/run_stage4.py",
    "precision": "audits/stage5/run_stage5.py",
    "timing": "audits/stage6/run_stage6.py",
    "root-audit": "audits/stage7/run_stage7.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[*COMMANDS, "check"])
    args = parser.parse_args(sys.argv[1:2])
    if args.command == "check":
        if sys.argv[2:]:
            parser.error("check takes no arguments")
        for script in ("historical/self_test.py", "historical/affine_current/test_offline.py"):
            subprocess.run([sys.executable, ROOT / script], check=True)
        return 0
    return subprocess.call([sys.executable, ROOT / COMMANDS[args.command], *sys.argv[2:]])


if __name__ == "__main__":
    sys.exit(main())
