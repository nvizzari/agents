"""Write a standalone interactive timeline to stdout."""

import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else os.getenv("RESULTS", "turns.jsonl"))
with path.open() as source:
    rows = [json.loads(line) for line in source if line.strip()]
if not rows:
    raise SystemExit("No turns recorded")
template = Path(__file__).with_suffix(".html").read_text()
print(template.replace("/*DATA*/", json.dumps(rows, allow_nan=False).replace("<", r"\u003c")))
