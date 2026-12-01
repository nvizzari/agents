"""Ablation on the turns with a Whisper embedding at every step (2,513 turns, 14 languages), folds by conversation."""
import sys
sys.path.insert(0, "/Users/nvt/git/oss/livekit/livekit-plugins/livekit-plugins-gradium/tools/eot")
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import anticipate as A
z = np.load(sys.argv[1])
emb = pd.DataFrame({"id": z["ids"], "t3": np.round(z["t"], 3)}).assign(row=np.arange(len(z["t"])))
E = z["emb"].astype(np.float32)
df = A.build_table(); df["t3"] = df.t.round(3)
m = df.merge(emb, on=["id","t3"])
G = A.GRADIUM; W = A.WORDS; EN = A.ENERGY
fams = {"gradium": G, "gradium+words": G+W, "energy": EN, "whisper": [], "energy+whisper": EN,
        "fused (gradium+words+energy)": G+W+EN, "fused+whisper": G+W+EN}
use_w = {"whisper", "energy+whisper", "fused+whisper"}
for H, frames, qs in ((0.16, "speech", [0.95, 0.98, 0.99]), (0.24, "all", [0.95, 0.97, 0.98, 0.99])):
    d = (m[m.to_end > 1e-6] if frames == "speech" else m).reset_index(drop=True)
    y = (d.to_end <= H + 1e-6).astype(int).to_numpy()
    Xe = E[d.row.to_numpy()]
    folds = list(GroupKFold(5).split(d, groups=d.conv))
    P = np.zeros((len(d), 32), np.float32)
    pcas = []
    for tr, te in folds:
        p = PCA(32, random_state=0).fit(Xe[tr]); pcas.append(p.transform(Xe).astype(np.float32))
    for name, cols in fams.items():
        s = np.zeros(len(d))
        for k, (tr, te) in enumerate(folds):
            X = d[cols].to_numpy(np.float32) if cols else np.zeros((len(d), 0), np.float32)
            if name in use_w: X = np.hstack([X, pcas[k]])
            s[te] = HistGradientBoostingClassifier(**A.PARAMS).fit(X[tr], y[tr]).predict_proba(X[te])[:,1]
        b = d.to_end.to_numpy() > 1e-6
        print(f"\n== H={H} frames={frames} {name}: AUC {roc_auc_score(y,s):.3f} AP {average_precision_score(y,s):.3f}; before end AUC {roc_auc_score(y[b],s[b]):.3f} AP {average_precision_score(y[b],s[b]):.3f}", flush=True)
        A.print_curve(f"H={H} {frames} {name}", A.curve(d, s, qs))
