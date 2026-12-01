"""Train, evaluate and export the learned end-of-turn scorer.

    python tools/eot/train.py report    # every comparison in the scorer comparisons
    python tools/eot/train.py policy    # passive-only weights for `collect.py --mode flush`
    python tools/eot/train.py export    # bundled weights + the test fixture
    python tools/eot/train.py set-presets --weights default --tuned data/sim/tune_x.json
                                        # write calibrated presets into a weights file
    python tools/eot/train.py export-held-out --out DIR   # one file per language, for eot-bench
    python tools/eot/train.py export-per-language --out F --entry fr --entry de=de,nl
                                        # one file, one weight set per language
    python tools/eot/train.py merge --out F fr=fr.json de=de.json
                                        # one file from single-set files

Features come from running `FeatureWindow` (the plugin's own code) over the recorded
streams, so training and live scoring share one implementation. A score is read at each
100 ms grid point of each annotated silence span from the last step with
`audio_time <= timestamp`, then scored with the eot-bench policy sweep.

The acoustic part (format 3) is trained the same way: the plugin's `AudioTail` and
encoder run on each turn's audio (`common.acoustic_events`), a logistic head turns each
fire's embedding into a probability, out-of-fold on the training languages so the trees
never read a score the head was fitted on, and the `fused` and acoustic `post_flush`
trees read it as `ac` / `ac_age`, fed through `Driver` as the plugin feeds it.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    DATA_DIR,
    DATASET,
    FIXTURE_PATH,
    FLUSH_SENT,
    LANGUAGES,
    REVISION,
    WEIGHTS_DIR,
    AcousticEvents,
    Driver,
    acoustic_events,
    default_bench_path,
    import_harness,
    iter_rows,
    raw_path,
    read_records,
)
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from livekit.plugins.gradium.stt_v2 import acoustic  # noqa: E402
from livekit.plugins.gradium.stt_v2.profiles import (  # noqa: E402
    DEFAULT_MIN_SILENCE as PRESET_MIN_SILENCE,
    PresetTable,
)
from livekit.plugins.gradium.stt_v2.scorer import (  # noqa: E402
    ACOUSTIC_FORMAT_VERSION,
    FEATURE_SET,
    FEATURES,
    FORMAT_VERSION,
    PER_LANGUAGE_FORMAT_VERSION,
    FeatureWindow,
    WeightsFile,
    load_weights,
    load_weights_file,
    weights_path,
)
from livekit.plugins.gradium.stt_v2.signals import Step, Word  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
import_harness()
from eot_harness.io import DEFAULT_MIN_SILENCE, _time_grid, span_label  # noqa: E402
from eot_harness.metrics import (  # noqa: E402
    compute_metrics_from_predictions,
    get_pareto_operating_points,
)

EPS = 1e-6
NON_EN = tuple(lang for lang in LANGUAGES if lang != "en")
COHORTS = ("general", "accented", "short_turns")
ACOUSTIC_FEATURES = ["ac", "ac_age"]
PASSIVE_FEATURES = [f for f in FEATURES if f not in ("steps_since_flush", *ACOUSTIC_FEATURES)]
POST_FLUSH_FEATURES = [f for f in FEATURES if f not in ACOUSTIC_FEATURES]
FUSED_FEATURES = PASSIVE_FEATURES + ACOUSTIC_FEATURES
ACOUSTIC_POST_FLUSH_FEATURES = POST_FLUSH_FEATURES + ACOUSTIC_FEATURES
PARAMS: dict[str, Any] = {
    "max_iter": 100,
    "learning_rate": 0.1,
    "max_leaf_nodes": 24,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}
META = ["id", "language", "cohort", "span_index", "timestamp", "silence_dur", "label"]
BENCH_OUT = "output/livekit__eot-bench-data__validation__min_silence_100ms"
REFERENCES = {
    "LiveKit v1.1 (committed)": "live_kit_turn_detector_adapter__turn_detector_v1.1",
    "Gradium (committed)": "gradium_streaming_adapter__default",
}


# --- feature table ------------------------------------------------------------------


class _Recorder:
    """Scorer-shaped wrapper that keeps the feature vector after every step."""

    def __init__(self) -> None:
        self.window = FeatureWindow()
        self.times: list[float] = []
        self.vectors: list[list[float]] = []
        self.flushed: list[bool] = []
        self.acoustic: list[bool] = []

    def on_step(self, step: Step) -> float:
        self.vectors.append(self.window.on_step(step))
        self.times.append(step.audio_time)
        self.flushed.append(self.window.flushed)
        self.acoustic.append(self.window.acoustic)
        return 0.0

    def on_word(self, word: Word, audio_time: float) -> None:
        self.window.on_word(word, audio_time)

    def on_flush(self) -> None:
        self.window.on_flush()

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        self.window.on_acoustic(score, audio_time)


def spans_by_id(langs: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    return {
        r["id"]: r["silence_spans"]
        for lang in langs
        for r in iter_rows(lang, ["id", "silence_spans"])
    }


def build_table(mode: str, langs: Iterable[str]) -> pd.DataFrame:
    """One row per (turn, span, grid point) with the features of the step scored there.

    The acoustic events are fed with each fire's position in `acoustic_events(mode,
    langs)` (plus one) in place of its score, so `ac_slot` names the fire in effect at
    each row (0: none) and `with_acoustic` fills `ac` for any head.
    """
    langs = list(langs)
    spans_of = spans_by_id(langs)
    events = acoustic_events(mode, langs)
    slots = np.arange(1, len(events.fire_ids) + 1, dtype=np.float64)
    meta: list[tuple[Any, ...]] = []
    feats: list[list[float]] = []
    flags: list[tuple[bool, bool]] = []
    zero = [0.0] * len(FEATURES)
    for rec in read_records(mode, langs):
        rec_ = _Recorder()
        driver = Driver(rec_, acoustic=events.scored(rec["id"], slots))
        for msg in rec["messages"]:
            driver.feed(msg)
        times = np.asarray(rec_.times)
        spans = spans_of[rec["id"]]
        for si, span in enumerate(spans):
            start, end = float(span["start"]), float(span["end"])
            if end - start < DEFAULT_MIN_SILENCE - EPS:
                continue
            label = span_label(spans, si)
            for t in _time_grid(start, end, 0.1):
                j = int(np.searchsorted(times, t + EPS, side="right")) - 1
                meta.append(
                    (rec["id"], rec["language"], rec["cohort"], si, t, round(t - start, 6), label)
                )
                feats.append(rec_.vectors[j] if j >= 0 else zero)
                flags.append((j >= 0, rec_.flushed[j] if j >= 0 else False))
    df = pd.DataFrame(meta, columns=META)
    df[list(FEATURES)] = np.asarray(feats, dtype=np.float64)
    df["has_step"] = [f[0] for f in flags]
    df["flushed"] = [f[1] for f in flags]
    df["y"] = (df["label"] == "eot").astype(int)
    df["ac_slot"] = df["ac"].astype(np.int64)
    df["ac"] = 0.0
    return df


def with_acoustic(df: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """`df` with `ac` set to the score of the fire in effect at each row."""
    slot = df["ac_slot"].to_numpy()
    out = df.copy()
    out["ac"] = np.where(slot > 0, np.asarray(scores)[np.maximum(slot - 1, 0)], 0.0)
    return out


# --- acoustic head ------------------------------------------------------------------

HEAD_PCA = 64
HEAD_C = 0.1


def head_model() -> Any:
    return make_pipeline(
        StandardScaler(),
        PCA(HEAD_PCA, random_state=0),
        LogisticRegression(C=HEAD_C, max_iter=2000),
    )


def fire_labels(events: AcousticEvents) -> np.ndarray:
    """1 for a fire at most 0.1 s before the end-of-turn silence starts, or later."""
    starts: dict[str, float] = {}
    for lang in set(events.fire_languages):
        for turn, spans in spans_by_id([lang]).items():
            ends = [s["start"] for s in spans if s["label"] == "eot"]
            starts[turn] = min(ends) if ends else np.inf
    first = np.array([starts[i] for i in events.fire_ids])
    return (events.fire_times >= first - 0.1).astype(int)


def acoustic_head(events: AcousticEvents, train: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Head scores of every fire, and the exported head trained on the fires in `train`.

    Training fires are scored out-of-fold (5 folds grouped by turn), so the trees never
    read a score the head was fitted on; the others by the head trained on all training
    fires, which is the one exported.
    """
    y = fire_labels(events)
    turns = np.array(events.fire_ids)
    x = events.embeddings
    scores = np.zeros(len(y))
    idx = np.flatnonzero(train)
    for tr, te in GroupKFold(n_splits=5).split(idx, groups=turns[idx]):
        model = head_model().fit(x[idx[tr]], y[idx[tr]])
        scores[idx[te]] = model.predict_proba(x[idx[te]])[:, 1]
    final = head_model().fit(x[train], y[train])
    if (~train).any():
        scores[~train] = final.predict_proba(x[~train])[:, 1]
    return scores, export_head(final)


def export_head(model: Any) -> dict[str, Any]:
    """Scaler, PCA and logistic regression folded into one linear map of the embedding."""
    scaler, pca, lr = (
        model.named_steps[k] for k in ("standardscaler", "pca", "logisticregression")
    )
    w = pca.components_.T @ lr.coef_.ravel()  # on the scaled embedding
    coef = w / scaler.scale_
    intercept = float(lr.intercept_[0] - w @ pca.mean_ - coef @ scaler.mean_)
    return {"coef": coef.astype(float).tolist(), "intercept": intercept}


# --- models -------------------------------------------------------------------------


def fit(df: pd.DataFrame, features: list[str], **params: Any) -> HistGradientBoostingClassifier:
    rows = df[df["has_step"]]
    model = HistGradientBoostingClassifier(**{**PARAMS, **params})
    model.fit(rows[features].to_numpy(), rows["y"].to_numpy())
    return model


def predict(
    model: HistGradientBoostingClassifier, df: pd.DataFrame, features: list[str]
) -> np.ndarray:
    p = model.predict_proba(df[features].to_numpy())[:, 1]
    return np.where(df["has_step"].to_numpy(), p, 0.0)


def oof(df: pd.DataFrame, features: list[str], folds: int = 5) -> np.ndarray:
    """Out-of-fold scores, folds grouped by turn: no turn is scored by a model that saw it."""
    out = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=folds).split(df, groups=df["id"]):
        out[te] = predict(fit(df.iloc[tr], features), df.iloc[te], features)
    return out


def english_oof(args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Out-of-fold scores of the English passive rows: 5 folds grouped by turn, the other
    13 languages always in training, the head and the trees trained without the fold.

    This is the honest estimate once English is in the training data: every other
    English number of weights trained on all 14 languages is in-sample.
    """
    passive = tables("passive", args.rebuild)
    en_mask = (passive.language == "en").to_numpy()
    en = passive[en_mask]
    out = {"passive": np.zeros(len(en)), "acoustic": np.zeros(len(en))}
    for _, te in GroupKFold(n_splits=5).split(en, groups=en["id"]):
        held = frozenset(en["id"].iloc[te])
        p_ac = acoustic_tables(list(LANGUAGES), args, exclude=held)[0]
        test = p_ac.id.isin(held).to_numpy()
        train_rows, test_rows = p_ac[~test], p_ac[test]
        # test rows in the same order as `en` (the table keeps its row order)
        pos = np.flatnonzero(np.isin(en["id"].to_numpy(), list(held)))
        out["passive"][pos] = predict(
            fit(train_rows, PASSIVE_FEATURES), test_rows, PASSIVE_FEATURES
        )
        out["acoustic"][pos] = fused_predict(train_rows, test_rows)
    return out


def fused_predict(train: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """The acoustic scorer on passive rows: `fused` trees (trained on `train` rows with an
    acoustic score in effect) where one is in effect in `df`, passive trees elsewhere."""
    out = predict(fit(train, PASSIVE_FEATURES), df, PASSIVE_FEATURES)
    on = (df["ac_slot"] > 0).to_numpy()
    if on.any():
        fused = fit(train[train["ac_slot"] > 0], FUSED_FEATURES)
        out[on] = predict(fused, df[on], FUSED_FEATURES)
    return out


def fallback(df: pd.DataFrame) -> np.ndarray:
    return np.where(df["has_step"], np.minimum(df["p2"], df["p3"]), 0.0)


def export_forest(model: HistGradientBoostingClassifier, features: list[str]) -> dict[str, Any]:
    """scikit-learn trees to the weights-file layout read by `scorer._Forest`."""
    trees = []
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        leaf = nodes["is_leaf"].astype(bool)
        trees.append(
            {
                "feature": np.where(leaf, -1, nodes["feature_idx"].astype(np.int64))
                .astype(int)
                .tolist(),
                "threshold": np.where(leaf, 0.0, nodes["num_threshold"]).astype(float).tolist(),
                "left": np.where(leaf, -1, nodes["left"].astype(np.int64)).astype(int).tolist(),
                "right": np.where(leaf, -1, nodes["right"].astype(np.int64)).astype(int).tolist(),
                "value": np.where(leaf, nodes["value"], 0.0).astype(float).tolist(),
            }
        )
    return {
        "features": features,
        "baseline": float(np.ravel(model._baseline_prediction)[0]),
        "trees": trees,
    }


# --- benchmark ----------------------------------------------------------------------


def on_plan_grid(df: pd.DataFrame) -> np.ndarray:
    """Grid points on the 100 ms grid, without the span end the harness appends.

    Early research numbers were computed on this grid. The harness grid (and every
    committed prediction file) also scores the span end itself, which gives the score one
    more chance to cut off a hold: about 80 ms more latency at the 5% budget for Gradium.
    """
    sd = df["silence_dur"].to_numpy()
    return np.isclose(np.round(sd * 10) / 10, sd, atol=1e-4)


def bench(
    df: pd.DataFrame, score: np.ndarray | pd.Series, *, plan_grid: bool = False
) -> dict[str, float]:
    preds = df[["id", "span_index", "timestamp", "silence_dur", "label"]].copy()
    preds["p_eot"] = np.clip(np.asarray(score, dtype=float), 0.0, 1.0)
    if plan_grid:
        preds = preds[on_plan_grid(preds)]
    return bench_predictions(preds)


def bench_predictions(preds: pd.DataFrame) -> dict[str, float]:
    trade, _ = compute_metrics_from_predictions(preds)
    lat = get_pareto_operating_points(trade, "cutoff_rate", [0.02, 0.05, 0.10])
    cut = get_pareto_operating_points(trade, "mean_latency", [0.3, 0.6])
    return {
        "lat2": lat.value.iloc[0] * 1000,
        "lat5": lat.value.iloc[1] * 1000,
        "lat10": lat.value.iloc[2] * 1000,
        "cut300": cut.value.iloc[0] * 100,
        "cut600": cut.value.iloc[1] * 100,
    }


def reference(bench_root: Path, lang: str, run: str, ids: set[str]) -> dict[str, float] | None:
    path = bench_root / BENCH_OUT / lang / run / "predictions.parquet"
    if not path.exists():
        return None
    p = pd.read_parquet(path)
    return bench_predictions(p[p["id"].isin(ids)])


def fmt_row(name: str, m: dict[str, float] | None) -> str:
    if m is None:
        return f"| {name} | n/a | n/a | n/a | n/a | n/a |"
    return (
        f"| {name} | {m['lat2']:.0f} ms | {m['lat5']:.0f} ms | {m['lat10']:.0f} ms "
        f"| {m['cut300']:.1f}% | {m['cut600']:.1f}% |"
    )


TABLE_HEAD = (
    "| Score | Latency @ 2% | Latency @ 5% | Latency @ 10% | Cut-offs @ 300 ms "
    "| Cut-offs @ 600 ms |\n|---|---|---|---|---|---|"
)


def table(title: str, rows: list[tuple[str, dict[str, float] | None]]) -> str:
    return "\n".join([f"\n{title}\n", TABLE_HEAD, *(fmt_row(n, m) for n, m in rows)])


# --- tables -------------------------------------------------------------------------


def tables(mode: str, rebuild: bool) -> pd.DataFrame:
    """Feature table of every recorded language, cached until a raw file changes.

    Raises:
        FileNotFoundError: A language has not been collected in this mode.
    """
    sources = [raw_path(mode, lang) for lang in LANGUAGES]
    cache = DATA_DIR / "derived" / f"{mode}.parquet"
    fresh = cache.exists() and all(
        s.stat().st_mtime < cache.stat().st_mtime for s in sources if s.exists()
    )
    if fresh and not rebuild:
        return pd.read_parquet(cache)
    df = build_table(mode, LANGUAGES)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


# --- commands -----------------------------------------------------------------------


def cmd_report(args: argparse.Namespace) -> None:
    df = tables("passive", args.rebuild)
    en, non_en = df[df.language == "en"], df[df.language != "en"]
    ids = set(en["id"])
    print(
        f"passive: {df['id'].nunique()} turns, {len(df)} grid rows; English "
        f"{len(ids)} turns, spans {en.drop_duplicates(['id', 'span_index']).label.value_counts().to_dict()}"
    )

    scores: dict[str, np.ndarray] = {}
    scores["Fallback `min(p2, p3)`"] = fallback(en)
    xling = fit(non_en, PASSIVE_FEATURES)
    scores["Learned, trained on 13 other languages (held out)"] = predict(
        xling, en, PASSIVE_FEATURES
    )
    p_ac = acoustic_tables(list(NON_EN), args)[0]
    en_ac, non_ac = p_ac[p_ac.language == "en"], p_ac[p_ac.language != "en"]
    scores["Learned + acoustic, trained on 13 other languages (held out)"] = fused_predict(
        non_ac, en_ac
    )
    en_oof = english_oof(args)
    scores["Learned, OOF on English, other languages in training"] = en_oof["passive"]
    scores["Learned + acoustic, OOF on English, other languages in training"] = en_oof["acoustic"]
    p_all = acoustic_tables(list(LANGUAGES), args)[0]
    scores["Learned, all 14 languages (IN-SAMPLE)"] = predict(
        fit(df, PASSIVE_FEATURES), en, PASSIVE_FEATURES
    )
    scores["Learned + acoustic, all 14 languages (IN-SAMPLE)"] = fused_predict(
        p_all, p_all[p_all.language == "en"]
    )
    scores["Learned, 5-fold OOF on English"] = oof(en, PASSIVE_FEATURES)
    all_oof = oof(df, PASSIVE_FEATURES)
    scores["Learned, 5-fold OOF on all 14 languages"] = all_oof[(df.language == "en").to_numpy()]

    results: dict[str, Any] = {"english": {}, "cohorts": {}, "languages": {}, "ablations": {}}
    refs = {n: reference(args.bench, "en", run, ids) for n, run in REFERENCES.items()}
    rows = [(n, bench(en, s)) for n, s in scores.items()]
    results["english"] = dict(rows) | refs
    print(table("English, all cohorts, harness grid", rows + list(refs.items())))
    prows = [(n, bench(en, s, plan_grid=True)) for n, s in scores.items()]
    results["english_plan_grid"] = dict(prows)
    print(table("English, all cohorts, plan grid (no span-end point)", prows))

    for cohort in COHORTS:
        mask = (en.cohort == cohort).to_numpy()
        sub = en[mask]
        crow = [(n, bench(sub, s[mask])) for n, s in scores.items()]
        cref = [
            (n, reference(args.bench, "en", run, set(sub["id"]))) for n, run in REFERENCES.items()
        ]
        results["cohorts"][cohort] = dict(crow + cref)
        print(table(f"English, cohort `{cohort}` ({sub['id'].nunique()} turns)", crow + cref))

    # per language: leave-one-language-out keeps every number held out
    lrows = []
    for lang in LANGUAGES:
        held = df[df.language == lang]
        model = xling if lang == "en" else fit(df[df.language != lang], PASSIVE_FEATURES)
        lids = set(held["id"])
        if lang == "en":
            held_ac, trained_ac = en_ac, non_ac
        else:
            lp = acoustic_tables([x for x in LANGUAGES if x != lang], args)[0]
            held_ac, trained_ac = lp[lp.language == lang], lp[lp.language != lang]
        m = {
            "fallback": bench(held, fallback(held)),
            "learned": bench(held, predict(model, held, PASSIVE_FEATURES)),
            "learned + acoustic": bench(held_ac, fused_predict(trained_ac, held_ac)),
            **{n: reference(args.bench, lang, run, lids) for n, run in REFERENCES.items()},
        }
        results["languages"][lang] = m
        lrows.append((lang, m))
        print(lang, {k: (round(v["lat5"]) if v else None) for k, v in m.items()}, flush=True)
    print(
        "\n| Language | Fallback @5% / @10% | Learned (other 13) @5% / @10% | Learned + acoustic (other 13) @5% / @10% | Gradium committed @5% / @10% | v1.1 committed @5% / @10% |"
    )
    print("|---|---|---|---|---|---|")
    for lang, m in lrows:
        cells = [
            "n/a" if v is None else f"{v['lat5']:.0f} / {v['lat10']:.0f} ms"
            for v in (
                m["fallback"],
                m["learned"],
                m["learned + acoustic"],
                m["Gradium (committed)"],
                m["LiveKit v1.1 (committed)"],
            )
        ]
        print(f"| {lang} | " + " | ".join(cells) + " |")

    # feature ablations and tree budget, cross-language
    ablations = {
        "all passive features": PASSIVE_FEATURES,
        "without word timing": [f for f in PASSIVE_FEATURES if f.startswith("p")],
        "4 horizons only": ["p0", "p1", "p2", "p3"],
    }
    arows = []
    for name, feats in ablations.items():
        arows.append((name, bench(en, predict(fit(non_en, feats), en, feats))))
    big = fit(non_en, PASSIVE_FEATURES, max_iter=300, learning_rate=0.06)
    arows.append(("300 trees, learning rate 0.06", bench(en, predict(big, en, PASSIVE_FEATURES))))
    results["ablations"] = dict(arows)
    print(table("Cross-language ablations (English, held out)", arows))

    out = DATA_DIR / "results_passive.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out}")


def flush_points(mode: str, langs: Iterable[str]) -> pd.DataFrame:
    """Where each flush landed: span, label, silence at the flush.

    Labels: `hold` / `eot` inside an annotated span, `leading` before the first word of
    the stream arrived, `speech` anywhere else (speech, or a pause shorter than a span).
    """
    langs = list(langs)
    spans_of = spans_by_id(langs)
    rows = []
    for rec in read_records(mode, langs):
        driver = Driver(_Recorder())
        heard = False
        for msg in rec["messages"]:
            heard = heard or msg.get("type") == "text"
            if msg.get("type") == FLUSH_SENT:
                t = driver.audio_time
                spans = spans_of[rec["id"]]
                hit = [
                    (si, s) for si, s in enumerate(spans) if s["start"] - EPS <= t <= s["end"] + EPS
                ]
                si, span = hit[0] if hit else (None, None)
                rows.append(
                    {
                        "id": rec["id"],
                        "language": rec["language"],
                        "t": t,
                        "span_index": si,
                        "label": span_label(spans, si)
                        if span
                        else ("speech" if heard else "leading"),
                        "silence": t - span["start"] if span else None,
                    }
                )
            driver.feed(msg)
    return pd.DataFrame(rows)


def cmd_report_flush(args: argparse.Namespace) -> None:
    passive = tables("passive", args.rebuild)
    flush = tables("flush", args.rebuild)
    key = ["id", "span_index", "timestamp"]
    p_en = passive[passive.language == "en"].reset_index(drop=True)
    f_en = flush[flush.language == "en"].reset_index(drop=True)

    pas = fit(passive[passive.language != "en"], PASSIVE_FEATURES)
    post = fit(flush[(flush.language != "en") & flush.flushed], POST_FLUSH_FEATURES)
    pas_score = predict(pas, p_en, PASSIVE_FEATURES)
    hybrid = np.where(
        f_en["flushed"],
        predict(post, f_en, POST_FLUSH_FEATURES),
        predict(pas, f_en, PASSIVE_FEATURES),
    )
    contaminated = predict(pas, f_en, PASSIVE_FEATURES)

    pts = flush_points("flush", ["en"])
    spans = p_en.drop_duplicates(["id", "span_index"])
    n_spans = spans.label.value_counts()
    flushed_spans = pts.dropna(subset=["span_index"]).drop_duplicates(["id", "span_index"])
    print(
        f"English flushes: {len(pts)} in {pts['id'].nunique()} turns; by span label {pts.label.value_counts().to_dict()}"
    )
    for lbl in ("hold", "eot"):
        got = flushed_spans[flushed_spans.label == lbl]
        print(
            f"  {lbl}: {len(got)}/{n_spans[lbl]} spans flushed ({100 * len(got) / n_spans[lbl]:.1f}%), "
            f"silence at flush p50 {got.silence.median():.2f} s, p90 {got.silence.quantile(0.9):.2f} s"
        )
    print(
        f"  turns with a wasted flush (in a hold): {pts[pts.label == 'hold']['id'].nunique()}/{p_en['id'].nunique()}"
    )

    # a flush must leave no trace once the speaker resumed: compare unflushed rows
    same = f_en[~f_en.flushed][key + ["p2"]].merge(p_en[key + ["p2"]], on=key)
    print(
        f"  unflushed grid points: {len(same)}, mean |p2 flush - p2 passive| "
        f"{np.abs(same.p2_x - same.p2_y).mean():.4f}; flushed grid points: "
        f"{int(f_en.flushed.sum())}"
    )

    # separation on the same grid points: post-flush steps vs the passive stream
    m = f_en[f_en.flushed][key + ["y"]].assign(
        post=hybrid[f_en.flushed.to_numpy()], contam=contaminated[f_en.flushed.to_numpy()]
    )
    m = m.merge(p_en[key].assign(passive=pas_score), on=key)
    print(f"\npost-flush grid points: {len(m)} ({m.y.mean() * 100:.0f}% in end-of-turn spans)")
    print(f"  ROC AUC, passive score on the passive stream: {roc_auc_score(m.y, m.passive):.3f}")
    print(f"  ROC AUC, post_flush score on the flush stream: {roc_auc_score(m.y, m.post):.3f}")
    print(f"  ROC AUC, passive weights on the flush stream:  {roc_auc_score(m.y, m.contam):.3f}")

    results = {}
    for plan_grid in (False, True):
        rows = [
            ("Passive only (passive stream)", bench(p_en, pas_score, plan_grid=plan_grid)),
            ("Passive + post_flush (flush stream)", bench(f_en, hybrid, plan_grid=plan_grid)),
            (
                "Passive weights on the flush stream (no post_flush set)",
                bench(f_en, contaminated, plan_grid=plan_grid),
            ),
        ]
        grid = "plan grid" if plan_grid else "harness grid"
        results[grid] = dict(rows)
        print(table(f"English, held out, {grid}: does the flush hurt the decision?", rows))
    (DATA_DIR / "results_flush.json").write_text(json.dumps(results, indent=1))


def training_meta(langs: list[str], modes: list[str], df: pd.DataFrame) -> dict[str, Any]:
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "split": "validation",
        "languages": langs,
        "streams": modes,
        "turns": int(df["id"].nunique()),
        "grid_rows": int(len(df)),
    }


def carried_acoustic_presets(path: Path) -> dict[str, Any]:
    """`carried_presets` for the acoustic trees: those of the file at `path`, else its
    format 1 presets, else the bundled default's. Stale until calibrated."""
    try:
        w = load_weights(path)
        presets, origin = (w.acoustic or w).presets, f"carried over from {path.name}"
    except (OSError, ValueError):
        presets, origin = load_weights("default").presets, "copied from the bundled default"
    print(f"{path.name} acoustic presets are {origin}; re-calibrate, then run `set-presets`")
    return presets.to_dict()


def carried_presets(path: Path, language: str | None = None) -> dict[str, Any]:
    """Presets for weights about to be written at `path` (its `language` entry, for a
    per-language file).

    Thresholds can only be calibrated once the trees exist, so a fresh export carries the
    presets of the file it replaces, or of the bundled default when there is none. They
    are stale until `simulate.py tune` has run on the new trees and `set-presets` has
    written the result.
    """
    where = path.name if language is None else f"{path.name} [{language}]"
    try:
        presets = load_weights(path, language).presets
        origin = f"carried over from the previous {where}"
    except (OSError, ValueError):
        presets, origin = load_weights("default").presets, "copied from the bundled default"
    print(f"{where}: presets are {origin}; re-calibrate, then run `set-presets`")
    return presets.to_dict()


def write_weights(
    name: str,
    description: str,
    langs: list[str],
    args: argparse.Namespace,
    *,
    with_flush: bool,
    presets: dict[str, Any],
    acoustic_presets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train and lay out one weight set. With `acoustic_presets`, a format 3 set: the
    format 1 trees plus the acoustic head and trees (which need the flush recordings)."""
    passive = tables("passive", args.rebuild)
    p_rows = passive[passive.language.isin(langs)]
    pas = fit(p_rows, PASSIVE_FEATURES)
    models = {"passive": (pas, PASSIVE_FEATURES)}
    training = {"passive": training_meta(langs, ["passive"], p_rows)}
    if with_flush:
        flush = tables("flush", args.rebuild)
        f_rows = flush[flush.language.isin(langs) & flush.flushed]
        models["post_flush"] = (fit(f_rows, POST_FLUSH_FEATURES), POST_FLUSH_FEATURES)
        training["post_flush"] = training_meta(langs, ["flush"], f_rows)
    else:
        models["post_flush"] = models["passive"]
        training["post_flush"] = {"note": "copy of passive: no flush data yet"}
    ready = recorded_server(langs, ["passive", "flush"] if with_flush else ["passive"])
    spec = {
        "format": FORMAT_VERSION,
        "name": name,
        "description": description,
        "model": ready["model_ext"],
        "delay_in_frames": ready["delay_in_frames"],
        "training": training,
        "params": {k: v for k, v in PARAMS.items() if k != "early_stopping"},
        "feature_set": FEATURE_SET,
        "presets": presets,
        "sets": {k: export_forest(m, f) for k, (m, f) in models.items()},
    }
    if acoustic_presets is not None:
        if not with_flush:
            raise SystemExit("the acoustic post_flush trees need the flush recordings")
        p_ac, f_ac, head = acoustic_tables(langs, args)
        # the acoustic trees only score steps with an acoustic score in effect
        p_ac = p_ac[p_ac.language.isin(langs) & (p_ac.ac_slot > 0)]
        f_ac = f_ac[f_ac.language.isin(langs) & f_ac.flushed & (f_ac.ac_slot > 0)]
        models["acoustic_fused"] = (fit(p_ac, FUSED_FEATURES), FUSED_FEATURES)
        models["acoustic_post_flush"] = (
            fit(f_ac, ACOUSTIC_POST_FLUSH_FEATURES),
            ACOUSTIC_POST_FLUSH_FEATURES,
        )
        spec["format"] = ACOUSTIC_FORMAT_VERSION
        spec["acoustic"] = {
            "encoder_sha256": acoustic.file_sha256(acoustic.ENCODER_FILE),
            "trigger": acoustic.TRIGGER,
            "head": head,
            "training": {
                "head": {
                    "embedding": "whisper-tiny encoder, 8 s window, pooled last 2 s ++ last 0.5 s",
                    "pca": HEAD_PCA,
                    "C": HEAD_C,
                    "label": "fire at most 0.1 s before the end-of-turn silence, or later",
                    "languages": langs,
                },
                "fused": training_meta(langs, ["passive"], p_ac),
                "post_flush": training_meta(langs, ["flush"], f_ac),
            },
            "presets": acoustic_presets,
            "sets": {
                "fused": export_forest(*models["acoustic_fused"]),
                "post_flush": export_forest(*models["acoustic_post_flush"]),
            },
        }
    return {"spec": spec, "models": models}


def acoustic_tables(
    langs: list[str], args: argparse.Namespace, exclude: frozenset[str] = frozenset()
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """The passive and flush tables with `ac` from a head trained on `langs` but not on
    the turns in `exclude` (out-of-fold on its training turns), and that head as
    exported."""
    passive = tables("passive", args.rebuild)
    flush = tables("flush", args.rebuild)
    p_events = acoustic_events("passive", LANGUAGES)
    train = np.isin(p_events.fire_languages, langs) & ~np.isin(p_events.fire_ids, list(exclude))
    scores, head = acoustic_head(p_events, train)
    # the flush recordings replay the same audio: same fires, so same scores by (turn, time)
    by_fire = dict(
        zip(zip(p_events.fire_ids, p_events.fire_times.round(3), strict=True), scores, strict=True)
    )
    f_events = acoustic_events("flush", LANGUAGES)
    f_scores = np.array(
        [by_fire[k] for k in zip(f_events.fire_ids, f_events.fire_times.round(3), strict=True)]
    )
    return with_acoustic(passive, scores), with_acoustic(flush, f_scores), head


def recorded_server(langs: list[str], modes: list[str]) -> dict[str, Any]:
    """The `ready` message every training stream shares.

    Weights are tied to one server model and model delay. A collection that straddles a
    server update would silently mix two models, so it is refused.

    Raises:
        SystemExit: The recordings come from more than one model or model delay.
    """
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    for mode in modes:
        for rec in read_records(mode, langs):
            ready = rec["ready"]
            seen.setdefault((ready["model_ext"], int(ready["delay_in_frames"])), ready)
    if len(seen) != 1:
        raise SystemExit(
            f"recordings span several (model_ext, delay_in_frames): {sorted(seen)}; "
            "re-collect them against one server model"
        )
    return next(iter(seen.values()))


def save(spec: dict[str, Any], path: Path) -> None:
    """Validate `spec` as the plugin reads it, then write it."""
    WeightsFile.from_dict(spec)  # raises on anything the plugin would refuse
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, separators=(",", ":")) + "\n")
    print(f"wrote {path} ({path.stat().st_size // 1024} KiB)")


def per_language_spec(entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A per-language weights file from single-set specs, keyed by language code.

    Every set must share one server model and model delay: a stream picks a set by its
    language, and the server it connects to runs one model.

    Raises:
        SystemExit: No entry, a code listed twice, or sets for different servers.
    """
    if not entries:
        raise SystemExit("a per-language file needs at least one language")
    codes = [code.strip().lower().replace("_", "-") for code in entries]
    if len(set(codes)) != len(codes):
        raise SystemExit(f"language codes listed twice: {sorted(entries)}")
    servers = {(spec["model"], spec["delay_in_frames"]) for spec in entries.values()}
    if len(servers) != 1:
        raise SystemExit(f"sets come from several (model, delay_in_frames): {sorted(servers)}")
    languages = {
        code: {k: v for k, v in spec.items() if k != "format"}
        for code, spec in zip(codes, entries.values(), strict=True)
    }
    return {"format": PER_LANGUAGE_FORMAT_VERSION, "languages": languages}


def _in_sample_note(langs: list[str]) -> str:
    seen = sorted(set(langs) & set(LANGUAGES))
    return f" Its eot-bench numbers are not held out on {', '.join(seen)}." if seen else ""


def cmd_policy(args: argparse.Namespace) -> None:
    out = write_weights(
        "policy-passive-xling",
        "passive weights for the flush collector",
        list(NON_EN),
        args,
        with_flush=False,
        # unused: the flush collector reads the score only
        presets=load_weights("default").presets.to_dict(),
    )
    save(out["spec"], DATA_DIR / "policy.json")


def encoder_probe() -> np.ndarray:
    """Seeded audio for the encoder parity check: 6 s of noise bursts, then 2 s of quiet."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(8 * acoustic.SAMPLE_RATE) * 3000.0
    x[: 6 * acoustic.SAMPLE_RATE] *= np.repeat(rng.uniform(0, 1, 60), acoustic.SAMPLE_RATE // 10)
    x[6 * acoustic.SAMPLE_RATE :] *= 0.01
    return x.astype(np.int16)


def write_fixture(models: dict[str, Any], weights_name: str, head: dict[str, Any]) -> None:
    """Pin a few held-out English turns and the scikit-learn score at every step.

    `turns` replay the format 1 trees; `acoustic_turns` the same turns with their acoustic
    events, scored by the exported head, through the acoustic trees. `encoder` pins the
    embedding of `encoder_probe()`, so a test sees the encoder and front end it runs
    still give what the head was trained on.
    """
    picks = []
    for mode, want in (("passive", 3), ("flush", 2)):
        for rec in read_records(mode, ["en"]):
            has_flush = any(m.get("type") == FLUSH_SENT for m in rec["messages"])
            if rec["audio_s"] < 6.0 and (mode == "passive" or has_flush):
                picks.append(rec)
                want -= 1
            if want == 0:
                break
    coef, intercept = np.asarray(head["coef"]), head["intercept"]
    out: dict[str, list[dict[str, Any]]] = {"turns": [], "acoustic_turns": []}
    for rec in picks:
        events = acoustic_events(rec["mode"], ["en"])
        z = events.embeddings.astype(np.float64) @ coef + intercept
        scored = events.scored(rec["id"], 1.0 / (1.0 + np.exp(-z)))
        for key, feed in (("turns", []), ("acoustic_turns", scored)):
            r = _Recorder()
            driver = Driver(r, acoustic=feed)
            log: list[list[Any]] = []
            pending = list(feed)
            for msg in rec["messages"]:
                if msg.get("type") == "step" and msg.get("total_duration_s"):
                    t = float(msg["total_duration_s"])
                    while pending and pending[0][0] <= t + 0.004:
                        log.append(["acoustic", *pending.pop(0)])
                step = driver.feed(msg)
                if msg.get("type") == FLUSH_SENT:
                    log.append(["flush"])
                elif step is not None:
                    log.append(["step", step.audio_time, *step.probs])
                elif msg.get("type") == "text":
                    log.append(["word", msg["text"], msg["start_s"]])
            x = np.asarray(r.vectors)
            flushed = np.asarray(r.flushed)
            on = np.asarray(r.acoustic) & (key == "acoustic_turns")
            expected = np.empty(len(x))
            masks = {
                "passive": ~flushed & ~on,
                "post_flush": flushed & ~on,
                "acoustic_fused": ~flushed & on,
                "acoustic_post_flush": flushed & on,
            }
            for name, mask in masks.items():
                if mask.any():
                    model, feats = models[name]
                    cols = [FEATURES.index(f) for f in feats]
                    expected[mask] = model.predict_proba(x[mask][:, cols])[:, 1]
            out[key].append(
                {"id": rec["id"], "mode": rec["mode"], "events": log, "expected": expected.tolist()}
            )
    encoder = {
        "sha256": acoustic.file_sha256(acoustic.ENCODER_FILE),
        "embedding": acoustic.load_encoder().embed(encoder_probe()).tolist(),
    }
    FIXTURE_PATH.write_text(
        json.dumps({"weights": weights_name, **out, "encoder": encoder}, separators=(",", ":"))
        + "\n"
    )
    n = sum(len(t["expected"]) for t in out["turns"] + out["acoustic_turns"])
    print(f"wrote {FIXTURE_PATH} ({n} steps)")


def cmd_export(args: argparse.Namespace) -> None:
    """The bundled weights, both trained on all 14 languages, English included: every
    English benchmark number they give is in-sample (`report` prints the out-of-fold
    estimate). `default.json` carries the format 1 presets of `all-languages.json`, whose
    format 1 trees it now shares, and both carry the same acoustic presets."""
    default = write_weights(
        "gradium-eot-all-v3",
        "Learned end-of-turn score trained on all 14 languages of eot-bench validation, "
        "English included, with the acoustic model: its English benchmark numbers are "
        "in-sample.",
        list(LANGUAGES),
        args,
        with_flush=True,
        presets=carried_presets(WEIGHTS_DIR / "all-languages.json"),
        acoustic_presets=carried_acoustic_presets(WEIGHTS_DIR / "default.json"),
    )
    save(default["spec"], WEIGHTS_DIR / "default.json")
    full = write_weights(
        "gradium-eot-all-v1.1",
        "Learned end-of-turn score trained on all 14 languages of eot-bench validation, "
        "English included: its English benchmark numbers are not held out.",
        list(LANGUAGES),
        args,
        with_flush=True,
        presets=carried_presets(WEIGHTS_DIR / "all-languages.json"),
        acoustic_presets=carried_acoustic_presets(WEIGHTS_DIR / "default.json"),
    )
    save(full["spec"], WEIGHTS_DIR / "all-languages.json")
    write_fixture(default["models"], "default", default["spec"]["acoustic"]["head"])


def cmd_export_held_out(args: argparse.Namespace) -> None:
    """Leave-one-language-out weights: `<lang>.json` trained on the 13 other languages.

    The eot-bench adapter scores each language with the file that never saw it (English
    uses the bundled `default`, which is the same thing). Never ship these in the plugin.
    """
    out_dir = Path(args.out)
    for lang in args.lang or [lang for lang in LANGUAGES if lang != "en"]:
        others = [x for x in LANGUAGES if x != lang]
        spec = write_weights(
            f"gradium-eot-loo-{lang}-v1",
            f"Learned end-of-turn score trained on the 13 eot-bench validation languages "
            f"other than {lang!r}; {lang!r} is held out. Same features and parameters as the "
            "bundled default weights.",
            others,
            args,
            with_flush=True,
            # the benchmark reads the score only; these mirror the bundled default
            presets=load_weights("default").presets.to_dict(),
            acoustic_presets=carried_acoustic_presets(WEIGHTS_DIR / "default.json"),
        )["spec"]
        save(spec, out_dir / f"{lang}.json")


def cmd_export_per_language(args: argparse.Namespace) -> None:
    """One weights file holding a weight set per language.

    `--entry CODE` trains the set for CODE on CODE's own turns; `--entry CODE=L1,L2`
    trains it on the listed languages. A language with no entry runs the plugin's
    fallback. Presets are carried over from the file's previous entry for the code, or
    from the bundled default: re-calibrate each entry, then `set-presets --language`.
    """
    out = Path(args.out)
    entries: dict[str, dict[str, Any]] = {}
    for item in args.entry:
        code, _, trained_on = item.partition("=")
        langs = trained_on.split(",") if trained_on else [code]
        unknown = sorted(set(langs) - set(LANGUAGES))
        if unknown:
            raise SystemExit(f"--entry {item}: no recordings for {unknown}")
        entries[code] = write_weights(
            f"gradium-eot-{code}-v1",
            f"Learned end-of-turn score for {code!r}, trained on {', '.join(langs)} of "
            "eot-bench validation." + _in_sample_note(langs),
            langs,
            args,
            with_flush=True,
            presets=carried_presets(out, code),
        )["spec"]
    save(per_language_spec(entries), out)


def cmd_merge(args: argparse.Namespace) -> None:
    """One per-language weights file from single-set files: `CODE=PATH` per language."""
    entries: dict[str, dict[str, Any]] = {}
    for item in args.entries:
        code, sep, path = item.partition("=")
        if not sep or not code or not path:
            raise SystemExit(f"expected CODE=PATH, got {item!r}")
        if load_weights_file(path).shared is None:
            raise SystemExit(f"{path}: already a per-language file")
        entries[code] = json.loads(weights_path(path).read_text())
    save(per_language_spec(entries), Path(args.out))


def cmd_set_presets(args: argparse.Namespace) -> None:
    """Write calibrated presets into a weights file (one entry of a per-language file).

    Each `--tuned` file is an output of `simulate.py tune`: eagerness -> {"profile": ...}.
    Levels absent from every file keep the presets the weights file already has.
    `--acoustic` writes the presets of the acoustic trees (format 3) instead.
    """
    path = weights_path(args.weights)
    root = json.loads(path.read_text())
    if load_weights_file(path).shared is None:
        if args.language is None:
            raise SystemExit(f"{path} holds one weight set per language: pass --language")
        spec = root["languages"].get(args.language)
        if spec is None:
            raise SystemExit(f"{path} has no weight set for {args.language!r}")
    elif args.language is not None:
        raise SystemExit(f"{path} holds one weight set for every language: drop --language")
    else:
        spec = root
    current = load_weights(path, args.language)
    tuned_for = current.acoustic if args.acoustic else current
    if tuned_for is None:
        raise SystemExit(f"{path} has no acoustic trees")
    knobs = tuned_for.presets.to_dict()
    for tuned_path in args.tuned:
        for level, entry in json.loads(Path(tuned_path).read_text()).items():
            profile = dict(entry["profile"])
            delay = profile.pop("delay_in_frames")
            if delay != current.delay_in_frames:
                raise SystemExit(
                    f"{tuned_path}: {level} was tuned at delay_in_frames={delay}, the weights "
                    f"were trained at {current.delay_in_frames}"
                )
            profile.pop("weights")
            min_silence = profile.pop("min_silence")
            if min_silence != PRESET_MIN_SILENCE:
                raise SystemExit(
                    f"{tuned_path}: {level} was tuned with min_silence={min_silence}; presets "
                    f"are calibrated at {PRESET_MIN_SILENCE}, the user's override sets it"
                )
            knobs[level] = profile
            print(f"{level}: from {tuned_path}")
    # validates levels, knob names, ranges and ordering
    table = PresetTable.from_dict(knobs, delay_in_frames=current.delay_in_frames)
    if args.acoustic:
        spec["acoustic"]["presets"] = table.to_dict()
    else:
        sets = spec.pop("sets")
        spec.update(presets=table.to_dict(), sets=sets)
    save(root, path)


def cmd_timing(args: argparse.Namespace) -> None:
    """Wall time of `LearnedScorer.on_step` (features + trees) on recorded English streams."""
    import time

    from livekit.plugins.gradium.stt_v2.scorer import LearnedScorer, load_weights

    weights = load_weights("default")
    per_step: list[float] = []
    for mode in ("passive", "flush"):
        for rec in read_records(mode, ["en"]):
            scorer = LearnedScorer(weights)
            driver = Driver(scorer)
            for msg in rec["messages"]:
                if msg.get("type") != "step":
                    driver.feed(msg)
                    continue
                t0 = time.perf_counter()
                driver.feed(msg)
                per_step.append(time.perf_counter() - t0)
    us = np.asarray(per_step) * 1e6
    print(
        f"{len(us)} steps (parse + features + trees): mean {us.mean():.0f} us, "
        f"p50 {np.median(us):.0f} us, p99 {np.quantile(us, 0.99):.0f} us, max {us.max():.0f} us"
    )


def cmd_policy_sim(args: argparse.Namespace) -> None:
    """How often EagerPolicy would flush on the passive streams, per span label."""
    from collect import EagerPolicy, EagerSettings

    from livekit.plugins.gradium.stt_v2.scorer import LearnedScorer, load_weights

    weights = load_weights(DATA_DIR / "policy.json")
    langs = args.lang or ["en"]
    spans_of = spans_by_id(langs)
    for eager in args.eager:
        settings = EagerSettings(args.pause_threshold, eager, args.min_silence, 0.16)
        hits = {"hold": 0, "eot": 0}
        totals = {"hold": 0, "eot": 0}
        silences = {"hold": [], "eot": []}
        for rec in read_records("passive", langs):
            scorer = LearnedScorer(weights)
            policy = EagerPolicy(scorer, settings)
            driver = Driver(scorer)
            spans = spans_of[rec["id"]]
            fired: dict[int, float] = {}
            for msg in rec["messages"]:
                step = driver.feed(msg)
                policy.on_message(msg)
                if step is not None and policy.should_flush(step, driver.score):
                    t = step.audio_time
                    for si, s in enumerate(spans):
                        if s["start"] - EPS <= t <= s["end"] + EPS and si not in fired:
                            fired[si] = t - s["start"]
                    # the passive stream never resumes the scorer; emulate one flush per pause
                    driver.feed({"type": FLUSH_SENT})
            for si, s in enumerate(spans):
                if s["end"] - s["start"] < DEFAULT_MIN_SILENCE - EPS:
                    continue
                lbl = span_label(spans, si)
                totals[lbl] += 1
                if si in fired:
                    hits[lbl] += 1
                    silences[lbl].append(fired[si])
        print(
            f"eager={eager:.2f}: holds flushed {100 * hits['hold'] / totals['hold']:.1f}%, "
            f"ends flushed {100 * hits['eot'] / totals['eot']:.1f}% "
            f"(silence at flush p50 {np.median(silences['eot']):.2f} s)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="recompute the cached feature tables")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report")
    sub.add_parser("report-flush")
    sub.add_parser("policy")
    sub.add_parser("export")
    held = sub.add_parser("export-held-out")
    held.add_argument("--out", required=True, help="directory for <lang>.json")
    held.add_argument("--lang", nargs="+", choices=LANGUAGES, help="default: all but en")
    presets = sub.add_parser("set-presets")
    presets.add_argument("--weights", required=True, help="bundled name or path to a weights file")
    presets.add_argument("--tuned", nargs="+", required=True, help="`simulate.py tune` outputs")
    presets.add_argument("--language", help="the entry to write, in a per-language file")
    presets.add_argument(
        "--acoustic", action="store_true", help="write the presets of the acoustic trees"
    )
    per_lang = sub.add_parser("export-per-language")
    per_lang.add_argument(
        "--out", required=True, help="weights file to write, with exactly the entries listed"
    )
    per_lang.add_argument(
        "--entry",
        action="append",
        required=True,
        metavar="CODE[=LANG,...]",
        help="a weight set for CODE, trained on CODE or the listed languages; repeatable",
    )
    merge = sub.add_parser("merge")
    merge.add_argument("--out", required=True, help="path of the weights file to write")
    merge.add_argument("entries", nargs="+", metavar="CODE=PATH", help="single-set files")
    sub.add_parser("timing")
    sim = sub.add_parser("policy-sim")
    sim.add_argument("--lang", nargs="+", choices=LANGUAGES)
    sim.add_argument("--eager", nargs="+", type=float, default=[0.3, 0.4, 0.5, 0.6])
    sim.add_argument("--pause-threshold", type=float, default=0.2)
    sim.add_argument("--min-silence", type=float, default=0.3)
    args = ap.parse_args()
    args.bench = default_bench_path()
    {
        "report": cmd_report,
        "report-flush": cmd_report_flush,
        "policy": cmd_policy,
        "export": cmd_export,
        "export-held-out": cmd_export_held_out,
        "set-presets": cmd_set_presets,
        "export-per-language": cmd_export_per_language,
        "merge": cmd_merge,
        "policy-sim": cmd_policy_sim,
        "timing": cmd_timing,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
