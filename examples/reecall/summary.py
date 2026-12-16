"""Nearest-rank percentiles across completed, uninterrupted turns in one results file."""

import json
import math
import os
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else os.getenv("RESULTS", "turns.jsonl"))
with path.open() as source:
    rows = [row for line in source if line.strip() and not (row := json.loads(line))["interrupted"]]
if not rows:
    raise SystemExit("No uninterrupted turns")
if (
    len(
        {
            (
                json.dumps(r.get("vad_config", {}), sort_keys=True),
                json.dumps(r.get("focus_config", {}), sort_keys=True),
                r.get("early_flush", False),
                json.dumps(r.get("turn_settings"), sort_keys=True),
                r.get("vad", "silero"),
                r["model"],
                r["language"],
                r["delay_in_frames"],
                r["warm_socket_ttl"],
            )
            for r in rows
        }
    )
    > 1
):
    raise SystemExit("Mixed configurations. Use a separate RESULTS file per configuration.")
print(f"{'metric (ms)':24} {'n':>5} {'p50':>9} {'p95':>9}")
for key in sorted({k for row in rows for k in row if k.endswith("_ms")}):
    values = sorted(row[key] for row in rows if key in row)
    p50, p95 = (values[math.ceil(len(values) * p) - 1] for p in (0.50, 0.95))
    print(f"{key:24} {len(values):5} {p50:9.1f} {p95:9.1f}")
