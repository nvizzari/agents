"""Small, stratified sample of LiveKit's EoT Benchmark (CC BY 4.0).

https://huggingface.co/datasets/livekit/eot-bench-data
Fetch only the selected audio from the public viewer. Times in the output
manifest are relative to the cropped WAV, with 320 ms of real or padded lead-in.
The sample deliberately includes long pauses. It cannot estimate their frequency.
"""

import argparse
import io
import json
import os
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

REVISION = "ae834af9e9bddf73d1f550c190aaeb99bf31f523"
LANGUAGES = ("en", "fr", "de", "es", "pt")
SAMPLES_PER_MS = 16
LEAD_MS = 320


def candidates(language: str, offset: int) -> list[dict[str, Any]]:
    params = urlencode(
        {
            "dataset": "livekit/eot-bench-data",
            "config": language,
            "split": "validation",
            "offset": offset,
            "length": 80,
        }
    )
    with urlopen(f"https://datasets-server.huggingface.co/rows?{params}", timeout=30) as response:
        records = json.load(response)["rows"]
    rows = []
    for record in records:
        row = record["row"]
        if row["cohort"] != "general" or not row["words"] or record.get("truncated_cells"):
            continue
        if REVISION not in row["audio"][0]["src"]:
            raise RuntimeError(
                "Hugging Face viewer revision changed. Review the sample before updating REVISION."
            )
        # Score the first substantial pause, avoiding earlier ambiguous endpoints.
        for span in row["silence_spans"]:
            pause_ms = round(1000 * (span["end"] - span["start"]))
            if pause_ms < 350:
                continue
            duration_ms = round(1000 * (span["start"] - row["words"][0]["start"]))
            if 600 <= duration_ms <= 6500 and pause_ms >= 550:
                if span["label"] == "eot" or (
                    row["duration"] >= span["end"] + 0.45
                    and any(w["start"] >= span["end"] - 0.1 for w in row["words"])
                ):
                    rows.append(dict(row, span=span, pause_ms=pause_ms, duration_ms=duration_ms))
            break
    return rows


def select(language: str, *, holdout: bool) -> list[dict[str, Any]]:
    pool = candidates(language, 80 if holdout else 0)
    chosen = []
    targets = (
        [(1800, 700), (3500, 1150)]
        if holdout
        else [(1400, 600), (2200, 800), (3000, 1000), (4000, 1300)]
    )
    for length, pause in targets:
        for label in ("eot", "hold"):
            # Spread speech lengths and pause lengths across the sample in each language.
            options = [r for r in pool if r["span"]["label"] == label]
            row = min(
                options,
                key=lambda r: (
                    abs(r["pause_ms"] - pause) if label == "hold" else 0,
                    abs(r["duration_ms"] - length),
                    r["id"],
                ),
            )
            chosen.append(row)
            pool.remove(row)
    return chosen


def write_clip(directory: Path, row: dict[str, Any]) -> dict[str, Any]:
    span = row["span"]
    first_ms = round(row["words"][0]["start"] * 1000)
    offset = first_ms - LEAD_MS
    end_ms = round(span["start"] * 1000) - offset
    hold = span["label"] == "hold"
    resume_ms = round(span["end"] * 1000) - offset if hold else None
    clip = directory / f"hf-{row['id']}.wav"
    if clip.parent != directory:
        raise ValueError("Invalid row id")
    if not clip.exists():
        url = row["audio"][0]["src"]
        if not url.startswith("https://datasets-server.huggingface.co/cached-assets/"):
            raise ValueError("Unexpected audio source")
        with urlopen(url, timeout=45) as response:
            data = io.BytesIO(response.read())
        with wave.open(data) as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (
                1,
                2,
                16000,
            ):
                raise ValueError(f"Unexpected WAV format for {row['id']}")
            source.setpos(max(offset, 0) * SAMPLES_PER_MS)
            # Retain up to 1.2 s of resumed speech, or the natural endpoint silence.
            stop = resume_ms + 1200 if resume_ms else end_ms + min(1500, row["pause_ms"])
            padding = max(-offset, 0)
            pcm = bytes(padding * SAMPLES_PER_MS * 2)
            pcm += source.readframes((stop - padding) * SAMPLES_PER_MS)
        partial = clip.with_suffix(".part")
        with wave.open(str(partial), "wb") as target:
            target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            target.writeframes(pcm)
        partial.replace(clip)
    return {
        "id": clip.stem,
        "wav": str(clip),
        "language": row["language"],
        "label": "hold" if hold else "end",
        "start_ms": LEAD_MS,
        "end_ms": end_ms,
        "resume_ms": resume_ms,
        "metadata": {
            "source": "livekit/eot-bench-data",
            "revision": REVISION,
            "row": row["id"],
            "offset_ms": offset,
            "messages": row["messages"],
            "words": " ".join(w["word"] for w in row["words"] if w["start"] < span["start"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--holdout", action="store_true", help="Sample 20 different clips from the next page."
    )
    args = parser.parse_args()
    root = Path(os.getenv("EVAL_DIR", "/tmp/reecall-eval"))
    directory = (args.out or root / ("holdout" if args.holdout else "hf")).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    if manifest.exists():
        cached = [json.loads(line) for line in manifest.read_text().splitlines()]
        if len(cached) == (4 if args.holdout else 8) * len(LANGUAGES) and all(
            row["metadata"]["revision"] == REVISION
            and Path(row["wav"]).parent == directory
            and Path(row["wav"]).is_file()
            for row in cached
        ):
            print(f"Using cached {manifest}")
            return
    with ThreadPoolExecutor(max_workers=4) as executor:
        batches = list(executor.map(lambda lang: select(lang, holdout=args.holdout), LANGUAGES))
        rows = [r for batch in zip(*batches, strict=True) for r in batch]
        records = list(executor.map(lambda r: write_clip(directory, r), rows))
    partial = manifest.with_suffix(".part")
    partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    partial.replace(manifest)
    print(f"Wrote {len(records)} examples to {manifest}")


if __name__ == "__main__":
    main()
