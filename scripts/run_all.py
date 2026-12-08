#!/usr/bin/env python3
"""One command: python scripts/run_all.py configs/pilot.yaml

Runs check -> optimise -> evaluate -> analyse. Safe to re-run after any interruption:
finished work is skipped and every LLM response is cached. Exit code 2 = needs a human
(missing key, out of credit, budget reached); the log says exactly what to do."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gatekeeper.cli import main  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(1)
    raise SystemExit(main(["run", sys.argv[1]]))
