"""Per-step table over passive recordings: FeatureWindow vector at every step + labels."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.home()/"git/oss/livekit/livekit-plugins/livekit-plugins-gradium/tools/eot"))
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import LANGUAGES, Driver, read_records, iter_rows
from livekit.plugins.gradium.stt_v2.scorer import FeatureWindow, FEATURES
from livekit.plugins.gradium.stt_v2.signals import Step, Word

OUT = Path(sys.argv[1])

class Rec:
    def __init__(self):
        self.w = FeatureWindow(); self.t=[]; self.v=[]
    def on_step(self, s):
        self.v.append(self.w.on_step(s)); self.t.append(s.audio_time); return 0.0
    def on_word(self, w, at): self.w.on_word(w, at)
    def on_flush(self): self.w.on_flush()
    def on_acoustic(self, *a): pass

def do_lang(lang):
    meta = {r["id"]: (r["silence_spans"], r["words"], r["duration"]) for r in iter_rows(lang, ["id","silence_spans","words","duration"])}
    rows=[]; vecs=[]
    for rec in read_records("passive", [lang]):
        spans, words, dur = meta[rec["id"]]
        r = Rec(); d = Driver(r)
        for m in rec["messages"]: d.feed(m)
        eot = [s for s in spans if s["label"]=="eot"]
        if not eot: continue
        eot_start = float(eot[-1]["start"])
        holds = [(float(s["start"]), float(s["end"])) for s in spans if s["label"]!="eot"]
        first_word = float(words[0]["start"]) if words else 0.0
        last_word_end = float(words[-1]["end"]) if words else eot_start
        for t, v in zip(r.t, r.v):
            in_hold = -1.0
            nxt_hold = 99.0
            for a,b in holds:
                if a <= t < b: in_hold = t - a
                if a > t: nxt_hold = min(nxt_hold, a - t)
            rows.append((rec["id"], lang, rec["cohort"], t, eot_start, last_word_end, first_word, in_hold, nxt_hold))
            vecs.append(v)
    df = pd.DataFrame(rows, columns=["id","language","cohort","t","eot_start","last_word_end","first_word","in_hold","to_hold"])
    df[list(FEATURES)] = np.asarray(vecs, dtype=np.float32)
    return df

if __name__ == "__main__":
    with Pool(10) as p:
        dfs = p.map(do_lang, LANGUAGES)
    df = pd.concat(dfs, ignore_index=True)
    df.to_parquet(OUT)
    print(df.shape, df.id.nunique())
