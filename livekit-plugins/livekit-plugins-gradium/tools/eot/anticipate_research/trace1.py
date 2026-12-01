import sys, dataclasses, numpy as np, argparse
sys.path.insert(0, "/Users/nvt/git/oss/livekit/livekit-plugins/livekit-plugins-gradium/tools/eot")
import simulate as S
from livekit.plugins.gradium.stt_v2.anticipation import Anticipator, load_anticipation_weights
from livekit.plugins.gradium.stt_v2.signals import Step
from pathlib import Path
w = load_anticipation_weights(Path(sys.argv[1]))
w = dataclasses.replace(w, knobs=dataclasses.replace(w.knobs, flush_threshold=0.15, max_flushes_per_turn=50, commit_threshold=0.0))
ns = argparse.Namespace(anticipate=sys.argv[1], anticipate_set=[], scorer="acoustic", set=[])
turns = S._split(S._with_energy(S._turns("passive", ["en"], "acoustic"), ns), "dev")[:int(sys.argv[2])]
prof = S._base_profile(ns, "responsive"); fac = S._factory("acoustic")
for t in turns:
    e = S.eot_start(t); ant = Anticipator(w)
    def obs(now, sig, prev, new, actions):
        if isinstance(sig, Step) and -0.6 <= now - e <= 0.8:
            en = ant.last_energy
            print(f"  {now-e:+.2f} sil={en.values[0] if en else -1:4.0f} lvl={en.values[1] if en else 0:6.1f} A={m.predictor.last_anticipation or 0:.2f} {prev.value}->{new.value} {[type(a).__name__ for a in actions]}")
    import simulate
    # access machine via closure hack: wrap TurnMachine
    orig = simulate.TurnMachine
    class TM(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); global m; m = self
    simulate.TurnMachine = TM
    print(t.id, "eot", e)
    S.simulate(t, prof, fac(t, prof), stop_after=e, anticipator=ant, observer=obs)
    simulate.TurnMachine = orig
