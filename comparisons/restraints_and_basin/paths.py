"""Where bench.py writes each run's log, and where its result tables are kept"""

import json
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
LOGS = HERE / "logs"


def done_record(log: Path | str) -> dict | None:
    """the last line child.py writes to a finished run's log, or None"""
    with open(log) as f:
        return next((json.loads(line) for line in f if '"done"' in line), None)
