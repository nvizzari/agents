import json, sys, numpy as np
from pathlib import Path
R = Path.home()/"git/oss/livekit/livekit-plugins/livekit-plugins-gradium/tools/eot/data/raw"
for tag in sys.argv[1:]:
    after=[]; normal=[]; ksteps=[]
    for f in (R/tag).glob("*.jsonl"):
        for line in f.open():
            rec = json.loads(line); at = 0.0; flushed_at=None; fsent=None; pend=None; steps_since=0
            for m in rec["messages"]:
                ty = m.get("type")
                if ty == "step":
                    t = float(m.get("total_duration_s") or 0)
                    if t > 0: at = t; steps_since += 1
                elif ty == "flush_sent": fsent = at; flushed_at = None
                elif ty == "flushed": flushed_at = at; steps_since = 0
                elif ty == "text":
                    pend = (float(m["start_s"]), at, flushed_at is not None and fsent is not None and float(m["start_s"]) < fsent + 0.16, fsent, steps_since)
                elif ty == "end_text" and pend:
                    st, a, post, fs, k = pend; stop = float(m["stop_s"])
                    (after if post and stop <= fs + 1e-6 else normal).append(a - stop); post = post and stop <= fs + 1e-6
                    if post: ksteps.append(k)
                    pend = None
    a = np.array(after); n = np.array(normal)
    print(tag, "post-flush words", len(a), "arrival_audio - stop pct 5/25/50/75/95/99:", np.percentile(a,[5,25,50,75,95,99]).round(3) if len(a) else None)
    print("   normal", len(n), np.percentile(n,[5,50,95]).round(3), "k after flushed", np.bincount(np.array(ksteps))[:12] if ksteps else None)
