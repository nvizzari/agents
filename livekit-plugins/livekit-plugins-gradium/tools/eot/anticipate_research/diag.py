import sys, dataclasses, numpy as np, argparse
sys.path.insert(0, "/Users/nvt/git/oss/livekit/livekit-plugins/livekit-plugins-gradium/tools/eot")
import simulate as S
from livekit.plugins.gradium.stt_v2.anticipation import Anticipator, load_anticipation_weights
from pathlib import Path
w = load_anticipation_weights(Path(sys.argv[1]))
over = S.parse_overrides(sys.argv[2:])
if over: w = dataclasses.replace(w, knobs=dataclasses.replace(w.knobs, **over))
ns = argparse.Namespace(anticipate=sys.argv[1], anticipate_set=[], scorer="acoustic", set=[])
turns = S._split(S._with_energy(S._turns("passive", ["en"], "acoustic"), ns), "dev")
prof = S._base_profile(ns, "responsive"); fac = S._factory("acoustic")
rows = []
for t in turns:
    e = S.eot_start(t)
    if e is None: continue
    tr = S.simulate(t, prof, fac(t, prof), stop_after=e, anticipator=Anticipator(w))
    c = [x for x in tr.commits if x[0] >= e - 1e-6]
    if not c: continue
    c = c[0]
    sc = S.score_turn(t, tr, prof, 0.32)
    rows.append((c[3], c[1] - e, c[0] - e, sc.delivery))
r = np.array(rows, dtype=float)
ant = r[:,0] == 1
print(f"turns {len(r)}, eot commit on an anticipated flush {ant.mean():.1%}")
for name, m in (("anticipated", ant), ("not", ~ant)):
    if m.any():
        print(name, "flush-eot p10/50/90", np.percentile(r[m,1],[10,50,90]).round(3), "decision", np.percentile(r[m,2],[10,50,90]).round(3), "delivery", np.percentile(r[m,3],[10,50,90]).round(3))
