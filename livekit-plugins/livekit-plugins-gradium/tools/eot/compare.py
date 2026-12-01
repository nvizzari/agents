"""STTv2's end-of-turn detection against a 0.2 s VAD stop + Smart Turn v3.2, same turns.

    python tools/eot/compare.py bench       # policy sweep: latency @5/10%, cut-offs @300/600 ms
    python tools/eot/compare.py --lang en,fr presets [--machine responsive=TAG ...]
    python tools/eot/compare.py presets     # fixed operating points: decision and delivery
    python tools/eot/compare.py cost        # CPU time per decision of each classifier

Smart Turn comes from eot-bench's committed predictions (`SmartTurnAudioAdapter`:
`smart-turn-v3.2-gpu.onnx`, one score per silence 0.2 s after its annotated start, on the
last 8 s of audio). The annotated silence start stands in for the VAD stop: a perfect
VAD, which favours that design by Silero's detection lag. Three Smart Turn rows:

- best policy: eot-bench's own sweep (threshold, action_delay >= 0.2 s, timeout);
- 0.2 s VAD stop: the same sweep with `action_delay` fixed at 0.2 s;
- Pipecat default: threshold 0.5, action at 0.2 s, 3 s fallback (`STOP_SECS`).

Every row is restricted to the turns this repository recorded (`data/raw/passive`), so
all rows score the same turns and spans. Our scores follow `train.py report`: in-sample
is the training of the bundled weights; out-of-fold and leave-one-language-out are the
honest estimates (README, "Never").

Delivery (`presets`) is when a usable final transcript reaches the agent, on the audio
clock from the annotated end-of-turn silence start. Ours is the simulator's delivery.
For Smart Turn paired with the same Gradium STT, a flush is sent at the decision (or at
the VAD stop, second column) and the final waits for its reply and the machine's
`FLUSH_SETTLE_STEPS`, modelled as `simulate.py` models ours.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import simulate as sim  # noqa: E402
import train as tr  # noqa: E402
from common import LANGUAGES, default_bench_path, turn_profile  # noqa: E402

from livekit.plugins.gradium.stt_v2.machine import FLUSH_SETTLE_STEPS  # noqa: E402
from livekit.plugins.gradium.stt_v2.signals import STEP_DURATION  # noqa: E402

SMART_TURN_RUN = "smart_turn_audio_adapter__cb4f57229a"
GRADIUM_RUN = "gradium_streaming_adapter__default"
VAD_STOP = 0.2  # pipecat `VAD_STOP_SECS`
PIPECAT_THRESHOLD = 0.5  # `local_smart_turn_v3.py`: complete when probability > 0.5
PIPECAT_FALLBACK = 3.0  # pipecat `STOP_SECS`
EAGERNESS = ("responsive", "balanced", "prudent")
EPS = 1e-6


def committed(lang: str, run: str, ids: set[str]) -> pd.DataFrame:
    path = default_bench_path() / tr.BENCH_OUT / lang / run / "predictions.parquet"
    p = pd.read_parquet(path)
    return p[p["id"].isin(ids)]


def sweep(
    preds: pd.DataFrame, *, score_point: float | None = None, **grid: Any
) -> dict[str, float]:
    trade, _ = tr.compute_metrics_from_predictions(preds, score_point_s=score_point, **grid)
    lat = tr.get_pareto_operating_points(trade, "cutoff_rate", [0.05, 0.10])
    cut = tr.get_pareto_operating_points(trade, "mean_latency", [0.3, 0.6])
    return {
        "lat5": lat.value.iloc[0] * 1000,
        "lat10": lat.value.iloc[1] * 1000,
        "cut300": cut.value.iloc[0] * 100,
        "cut600": cut.value.iloc[1] * 100,
    }


def smart_turn_rows(preds: pd.DataFrame) -> list[tuple[str, dict[str, float]]]:
    return [
        ("Smart Turn v3.2, best policy (eot-bench)", sweep(preds, score_point=VAD_STOP)),
        (
            "Smart Turn v3.2, action at 0.2 s VAD stop",
            sweep(preds, score_point=VAD_STOP, action_delays=[VAD_STOP]),
        ),
    ]


def fmt(rows: list[tuple[str, dict[str, float]]], title: str) -> str:
    out = [
        f"\n{title}\n",
        "| Score | Latency @ 5% | Latency @ 10% | Cut-offs @ 300 ms | Cut-offs @ 600 ms |",
        "|---|---|---|---|---|",
    ]
    for name, m in rows:
        out.append(
            f"| {name} | {m['lat5']:.0f} ms | {m['lat10']:.0f} ms | {m['cut300']:.1f}% "
            f"| {m['cut600']:.1f}% |"
        )
    return "\n".join(out)


def cmd_bench(args: argparse.Namespace) -> None:
    df = tr.tables("passive", False)
    langs = args.lang or list(LANGUAGES)
    # English: in-sample (bundled training), out-of-fold, held out from 13 languages
    en = df[df.language == "en"]
    ids = set(en["id"])
    p_all = tr.acoustic_tables(list(LANGUAGES), args)[0]
    oof = tr.english_oof(args)
    p13 = tr.acoustic_tables(list(tr.NON_EN), args)[0]
    rows = [
        (
            "STTv2 fused, in-sample (bundled weights)",
            tr.bench(
                p_all[p_all.language == "en"],
                tr.fused_predict(p_all, p_all[p_all.language == "en"]),
            ),
        ),
        ("STTv2 fused, 5-fold OOF on English", tr.bench(en, oof["acoustic"])),
        (
            "STTv2 fused, trained on the 13 other languages",
            tr.bench(
                p13[p13.language == "en"],
                tr.fused_predict(p13[p13.language != "en"], p13[p13.language == "en"]),
            ),
        ),
        ("STTv2 Gradium-only, 5-fold OOF on English", tr.bench(en, oof["passive"])),
        (
            "Gradium raw head (eot-bench committed)",
            tr.bench_predictions(committed("en", GRADIUM_RUN, ids)),
        ),
        *smart_turn_rows(committed("en", SMART_TURN_RUN, ids)),
    ]
    print(fmt(rows, f"English, {len(ids)} turns, all cohorts"), flush=True)

    # every language pooled: in-sample, and each language scored by weights trained on
    # the 13 others
    held: list[pd.DataFrame] = []
    held_plain: list[pd.DataFrame] = []
    for lang in langs:
        lp = tr.acoustic_tables([x for x in LANGUAGES if x != lang], args)[0]
        test, train_rows = lp[lp.language == lang], lp[lp.language != lang]
        held.append(test.assign(score=tr.fused_predict(train_rows, test)))
        plain = df[df.language == lang]
        model = tr.fit(df[df.language != lang], tr.PASSIVE_FEATURES)
        held_plain.append(plain.assign(score=tr.predict(model, plain, tr.PASSIVE_FEATURES)))
        print(f"  {lang} held out", flush=True)
    held_df, plain_df = pd.concat(held), pd.concat(held_plain)
    all_ids = set(held_df["id"])
    in_sample = p_all[p_all["id"].isin(all_ids)]
    st = pd.concat(committed(lang, SMART_TURN_RUN, all_ids) for lang in langs)
    gr = pd.concat(committed(lang, GRADIUM_RUN, all_ids) for lang in langs)
    rows = [
        (
            "STTv2 fused, in-sample (bundled weights)",
            tr.bench(in_sample, tr.fused_predict(p_all, in_sample)),
        ),
        ("STTv2 fused, each language held out", tr.bench(held_df, held_df["score"])),
        ("STTv2 Gradium-only, each language held out", tr.bench(plain_df, plain_df["score"])),
        ("Gradium raw head (eot-bench committed)", tr.bench_predictions(gr)),
        *smart_turn_rows(st),
    ]
    print(fmt(rows, f"{len(langs)} languages pooled, {len(all_ids)} turns"))


# --- fixed operating points -----------------------------------------------------------


def settled(flush_t: np.ndarray, rtt: float) -> np.ndarray:
    """When the final is usable for a flush sent at `flush_t` (see `simulate._arrival`)."""
    x = flush_t + FLUSH_SETTLE_STEPS * STEP_DURATION
    return np.maximum(x, flush_t + rtt + FLUSH_SETTLE_STEPS * sim.CATCHUP_STEP)


def pipecat_point(turns: list[sim.Turn], rtt: float) -> dict[str, float]:
    """Smart Turn's default after a 0.2 s VAD stop, on the turns' annotated spans."""
    ids = {t.id for t in turns}
    langs = sorted({t.language for t in turns})
    p = pd.concat(committed(lang, SMART_TURN_RUN, ids) for lang in langs)
    at = p[np.isclose(p["silence_dur"], VAD_STOP, atol=1e-4)]
    score = {(r.id, r.span_index): r.p_eot for r in at.itertuples()}
    lat, holds, cut = [], 0, 0
    for t in turns:
        for s in t.spans:
            dur = s["end"] - s["start"]
            if dur < sim.MIN_SPAN - EPS:
                continue
            si = t.spans.index(s)
            fires = score.get((t.id, si), 0.0) > PIPECAT_THRESHOLD
            if s["label"] == "eot":
                lat.append(VAD_STOP if fires else PIPECAT_FALLBACK)
            elif sim.MIN_HOLD - EPS <= dur <= sim.MAX_HOLD + EPS:
                holds += 1
                cut += (fires and dur > VAD_STOP + EPS) or dur > PIPECAT_FALLBACK + EPS
    d = np.asarray(lat)
    at_decision = settled(d, rtt)
    at_vad = np.maximum(d, settled(np.full_like(d, VAD_STOP), rtt))
    return {
        "dec": d,
        "dlv": at_decision,
        "dlv_vad": at_vad,
        "cut": cut / holds,
    }


def ms(v: np.ndarray) -> str:
    return f"{v.mean() * 1000:.0f} / {np.median(v) * 1000:.0f} / {np.quantile(v, 0.9) * 1000:.0f}"


def cmd_presets(args: argparse.Namespace) -> None:
    """Our presets as the plugin runs them (acoustic model on), next to Pipecat's default.

    `passive`: every recorded turn, preflight as the preset sets it; the steps after an
    eager flush come from the unflushed stream (simulate.py docstring: approximate).
    The exact numbers come from machine-mode recordings (`--machine`), 60 turns per
    language, replayed with each preset's knobs.
    """
    langs = args.lang or ["en"]
    rows = []
    tags = dict(t.split("=", 1) for t in args.machine or [])
    turns = sim._turns("passive", langs, "acoustic")
    factory = sim._factory("acoustic")
    for e in EAGERNESS:
        profile = turn_profile("acoustic", e)
        if tags:
            # the machine recording made at this preset's eager threshold: exact replay
            turns = sim._turns(tags[e], langs, "acoustic")
        scores = sim.run(turns, profile, factory, flush_rtt=args.flush_rtt)
        timed = [s for s in scores if s.eot and not s.ended_early]
        s = sim.summarize(scores)
        dec = np.asarray([x.decision for x in timed])
        dlv = np.asarray([x.delivery for x in timed])
        rows.append((f"STTv2 `{e}`", ms(dec), ms(dlv), "", s.cut_rate, s.cut_incl))
    pc = pipecat_point(turns, args.flush_rtt)
    rows.append(
        (
            "0.2 s VAD + Smart Turn v3.2 (p > 0.5, 3 s fallback)",
            ms(pc["dec"]),
            ms(pc["dlv"]),
            ms(pc["dlv_vad"]),
            pc["cut"],
            float("nan"),
        )
    )
    source = ", ".join(tags.values()) if tags else "passive recordings"
    print(f"\n{', '.join(langs)}: {len(turns)} turns ({source}), flush rtt {args.flush_rtt}")
    print(
        "| Design | Decision mean / p50 / p90 | Final, flush at decision | Final, flush at VAD stop | Cut-offs (holds) | Cut-offs incl. speech |"
    )
    print("|---|---|---|---|---|---|")
    for name, a, b, c, cut, incl in rows:
        print(
            f"| {name} | {a} ms | {b} ms | {c + ' ms' if c else '-'} | {cut:.1%} | {'-' if incl != incl else f'{incl:.1%}'} |"
        )


def cmd_cost(args: argparse.Namespace) -> None:
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    from livekit.plugins.gradium.stt_v2 import acoustic
    from livekit.plugins.gradium.stt_v2.scorer import load_weights

    rng = np.random.default_rng(0)
    pcm24 = (rng.standard_normal(8 * 24000) * 3000).astype(np.int16)
    model = acoustic.load_model(load_weights("default").acoustic)
    assert model is not None
    model.score(pcm24)
    n = 30
    t0 = time.perf_counter()
    for _ in range(n):
        model.score(pcm24)
    ours = (time.perf_counter() - t0) / n
    print(f"STTv2 acoustic (int8 Whisper-tiny encoder + head, 8 s): {ours * 1000:.1f} ms/call")
    # pipecat's own feature code, from a checkout next to this one
    sys.path.insert(0, str(Path.home() / "git/oss/pipecat/src"))
    from pipecat.audio.turn.smart_turn._whisper_features import (  # type: ignore[import-not-found]
        compute_whisper_log_mel_features,
    )

    audio = rng.standard_normal(8 * 16000).astype(np.float32) * 0.1
    for name in ("smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-gpu.onnx"):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1  # pipecat's default `cpu_count`
        sess = ort.InferenceSession(
            hf_hub_download("pipecat-ai/smart-turn-v3", name),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        # what `LocalSmartTurnAnalyzerV3._predict_endpoint` runs per decision
        feed = {"input_features": None}
        times = []
        for i in range(n + 1):
            t0 = time.perf_counter()
            feats = compute_whisper_log_mel_features(audio, do_normalize=True)
            feed["input_features"] = np.expand_dims(feats, 0).astype(np.float32)
            sess.run(None, feed)
            if i:  # the first call warms the session up
                times.append(time.perf_counter() - t0)
        print(
            f"Smart Turn {name} (features + inference, 1 thread): {np.mean(times) * 1000:.1f} ms/call"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--lang",
        type=lambda v: [x for x in v.split(",") if x in LANGUAGES] or None,
        help="comma-separated languages (default: English for `presets`, all for `bench`)",
    )
    ap.add_argument("--flush-rtt", type=float, default=0.34)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bench")
    pr = sub.add_parser("presets")
    pr.add_argument(
        "--machine",
        nargs="+",
        metavar="EAGERNESS=TAG",
        help="replay each preset on its machine-mode recording instead of the passive ones",
    )
    sub.add_parser("cost")
    args = ap.parse_args()
    args.rebuild = False
    args.machine = getattr(args, "machine", None)
    {"bench": cmd_bench, "presets": cmd_presets, "cost": cmd_cost}[args.cmd](args)


if __name__ == "__main__":
    main()
