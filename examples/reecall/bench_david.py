"""Extract a small local test set from David AI's 2025-11-10 conversations.

The source has aligned words, not intent labels. We infer turn outcomes from
what the speakers did next. A brief acknowledgment during sustained partner
speech is a backchannel. A speaker who starts during partner speech and keeps
the floor after the partner stops is a likely interruption. A pause without a
speaker change is a hold. A handoff to a substantial reply is an end.

The recordings and manifest are private. Keep them outside version control.
This script reads local files only. Rerunning it reuses completed WAV pairs.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import wave
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path("/data/datasets/conversations/davidai/2025-11-10")
LANGUAGES = ("de", "en", "es", "fr", "pt")
LABELS = ("backchannel", "interrupt", "hold", "end")
LEAD_MS = 400
TAIL_MS = 1500
# Join words across short pauses to avoid counting gaps between syllables as turns.
BREAK_MS = 400


@dataclass(frozen=True)
class Speech:
    start: int
    end: int
    words: int
    ending: str

    @property
    def duration(self) -> int:
        return self.end - self.start


def stretches(path: Path) -> list[Speech]:
    """Group the word alignments on one speaker's isolated microphone."""
    with path.with_suffix(".transcribe2_aligned.json").open() as source:
        chunks = json.load(source)["chunks"]
    turns: list[Speech] = []
    for word in chunks:
        start, end = word["timestamp"]
        if start is None or end is None or end <= start or not word["text"].strip():
            continue
        a, b = round(start * 1000), round(end * 1000)
        if turns and a - turns[-1].end < BREAK_MS:
            last = turns.pop()
            turns.append(
                Speech(last.start, max(last.end, b), last.words + 1, word["text"].strip()[-1])
            )
        else:
            turns.append(Speech(a, b, 1, word["text"].strip()[-1]))
    return turns


def cases(
    caller: list[Speech], partner: list[Speech]
) -> Iterator[tuple[str, Speech, Speech | None, Speech]]:
    """Use only isolated, short turns and leave ambiguous handoffs out."""
    for i, current in enumerate(caller):
        if current.start < LEAD_MS or (i and current.start - caller[i - 1].end < LEAD_MS + 150):
            continue
        following = caller[i + 1] if i + 1 < len(caller) else None
        resume = following.start if following else float("inf")
        overlaps = [p for p in partner if p.start < current.end and p.end > current.start]
        if overlaps:
            other = overlaps[0]
            # Require established speech before the timed overlap. A boundary
            # within 150 ms can simply be an alignment error.
            if other.start > current.start - 500 or other.end < current.start + 150:
                continue
            if (
                150 <= current.duration <= 1000
                # Avoid fragments or questions, without testing a policy on its own word list.
                and (not i or current.start - caller[i - 1].end >= TAIL_MS)
                and current.words <= 2
                and current.ending not in "?,:…-"
                and other.end >= current.end + 600
                and resume - current.end >= TAIL_MS
            ):
                yield "backchannel", current, None, other
            if (
                1000 <= current.duration <= 4500
                and current.words >= 4
                and current.end - other.end >= 700
                and len(overlaps) == 1
                and resume - current.end >= TAIL_MS
            ):
                yield "interrupt", current, None, other
            continue
        if current.words < 3 or not 750 <= current.duration <= 4500:
            continue
        other = next((p for p in partner if p.start >= current.end), None)
        if not other:
            continue
        if (
            following
            and 450 <= resume - current.end <= 1800
            and following.words >= 2
            and 450 <= following.duration <= 3500
            and other.start > following.end
            and (i + 2 == len(caller) or caller[i + 2].start - following.end >= TAIL_MS)
        ):
            yield "hold", current, following, other
        if (
            other.start - current.end <= 1000
            and other.words >= 4
            and other.duration >= 900
            and resume >= max(other.end, current.end + TAIL_MS)
        ):
            yield "end", current, None, other


def clip(path: Path, output: Path, start_ms: int, duration_ms: int) -> None:
    if output.exists():
        return
    with wave.open(str(path)) as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (24000, 1, 2):
            raise ValueError(f"{path} is not 24 kHz mono PCM16")
        source.setpos(start_ms * 24)
        samples = np.frombuffer(source.readframes(duration_ms * 24), dtype="<i2")
        if len(samples) < duration_ms * 24:
            raise ValueError(f"Clipped recording: {path}")
    audio = resample_poly(samples.astype(np.float64), 2, 3)
    tmp = output.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(np.rint(audio).clip(-32768, 32767).astype("<i2").tobytes())
    tmp.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--out", type=Path, default=Path(os.getenv("EVAL_DIR", "/tmp/reecall-eval")) / "david"
    )
    parser.add_argument("--per-language", type=int, default=3, help="Per label and language")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.per_language < 1:
        parser.error("--per-language must be positive")
    os.umask(0o077)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pairs: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with (args.root / "0_metadata.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            pairs[row["language"], row["id"]].append(row)
    rng = random.Random(args.seed)
    counts: Counter[tuple[str, str]] = Counter()
    seen: set[tuple[str, str]] = set()
    manifest = output / "manifest.jsonl"
    temp = manifest.with_suffix(".tmp")
    with temp.open("w") as out:
        for lang in LANGUAGES:
            conversations = sorted(k for k in pairs if k[0] == lang and len(pairs[k]) == 2)
            rng.shuffle(conversations)
            for key in conversations:
                if all(counts[lang, label] >= args.per_language for label in LABELS):
                    break
                rows = sorted(pairs[key], key=lambda r: r["speaker_index"])
                paths = [args.root / r["audio_file_path"] for r in rows]
                if not all(p.with_suffix(".transcribe2_aligned.json").exists() for p in paths):
                    continue
                turns = [stretches(p) for p in paths]
                candidates = [
                    (side, *case)
                    for side in range(2)
                    for case in cases(turns[side], turns[1 - side])
                ]
                rng.shuffle(candidates)
                selected: set[str] = set()
                for side, label, turn, following, partner in candidates:
                    row = rows[side]
                    speaker = row["speaker_id"]
                    if (
                        label in selected
                        or counts[lang, label] >= args.per_language
                        or (speaker, label) in seen
                    ):
                        continue
                    offset = turn.start - LEAD_MS
                    final = following.end if following else turn.end
                    duration = final - offset + TAIL_MS
                    if offset + duration >= float(row["duration_s"]) * 1000:
                        continue
                    ref = f"{row['audio_file_path']}:{offset}:{duration}"
                    ident = f"david-{lang}-{label}-{hashlib.sha256(ref.encode()).hexdigest()[:12]}"
                    wav = output / f"{ident}.wav"
                    partner_wav = output / f"{ident}-partner.wav"
                    clip(paths[side], wav, offset, duration)
                    clip(paths[1 - side], partner_wav, offset, duration)
                    record = {
                        "id": ident,
                        "label": label,
                        "language": lang,
                        "wav": str(wav),
                        "partner_wav": str(partner_wav),
                        "start_ms": LEAD_MS,
                        "end_ms": turn.end - offset,
                        "final_ms": final - offset,
                        "resume_ms": following.start - offset if following else None,
                        "duration_ms": duration,
                        "source": row["audio_file_path"],
                        "offset_ms": offset,
                        "word_count": turn.words,
                        "partner_start_ms": partner.start - offset,
                        "partner_end_ms": partner.end - offset,
                        "speaker_hash": hashlib.sha256(speaker.encode()).hexdigest()[:12],
                        "label_source": "inferred_from_aligned_words",
                    }
                    print(json.dumps(record), file=out, flush=True)
                    counts[lang, label] += 1
                    seen.add((speaker, label))
                    selected.add(label)
            print(lang, {k: counts[lang, k] for k in LABELS}, flush=True)
    if any(
        counts[language, label] != args.per_language for language in LANGUAGES for label in LABELS
    ):
        raise SystemExit("Insufficient independent samples for some language/label pairs")
    temp.replace(manifest)


if __name__ == "__main__":
    main()
