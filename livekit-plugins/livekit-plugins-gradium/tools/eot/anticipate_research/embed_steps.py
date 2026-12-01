"""Whisper-tiny (plugin encoder) embedding of the audio up to every step, for a subset of turns."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home()/"git/oss/livekit/livekit-plugins/livekit-plugins-gradium/tools/eot"))
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import LANGUAGES, iter_rows, turn_pcm
from livekit.plugins.gradium.stt_v2 import acoustic

STEPS = sys.argv[1]; OUT = Path(sys.argv[2]); PER_LANG = int(sys.argv[3])

def job(args):
    lang, ids, times = args
    enc = acoustic.load_encoder()
    out = []
    want = set(ids)
    for row in iter_rows(lang, ["id","audio"]):
        if row["id"] not in want: continue
        pcm = turn_pcm(row)
        for t in times[row["id"]]:
            out.append((row["id"], t, enc.embed(pcm[: int(round(t * 24000))]).astype(np.float16)))
    return out

if __name__ == "__main__":
    df = pd.read_parquet(STEPS, columns=["id","language","t","eot_start","first_word"])
    df = df[(df.t >= df.first_word) & (df.t < df.eot_start + 0.5)]
    rng = np.random.default_rng(0)
    jobs = []
    for lang in LANGUAGES:
        ids = sorted(df[df.language==lang].id.unique())
        pick = sorted(rng.choice(ids, size=min(PER_LANG, len(ids)), replace=False).tolist())
        sub = df[df.id.isin(pick)]
        times = {i: g.t.tolist() for i, g in sub.groupby("id")}
        for chunk in np.array_split(np.array(pick), max(1, len(pick)//20)):
            jobs.append((lang, chunk.tolist(), {i: times[i] for i in chunk}))
    print(len(jobs), "jobs", sum(len(v) for j in jobs for v in j[2].values()), "frames", flush=True)
    res = []
    with Pool(10) as p:
        for k, r in enumerate(p.imap_unordered(job, jobs)):
            res.extend(r)
            if k % 20 == 0: print(k, len(res), flush=True)
    emb = np.stack([r[2] for r in res])
    np.savez(OUT, ids=np.array([r[0] for r in res]), t=np.array([r[1] for r in res]), emb=emb)
    print("done", emb.shape)
