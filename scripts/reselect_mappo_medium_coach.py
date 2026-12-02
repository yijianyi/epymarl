#!/usr/bin/env python3
"""Reselect MAPPO Medium coaches from existing training artifacts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tabx_coach_reselection import main

if __name__ == "__main__":
    raise SystemExit(main())
