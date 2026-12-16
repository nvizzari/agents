"""Add two small, disjoint batches from new pages of the public benchmark."""

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capture import ROOT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_hf import LANGUAGES, candidates, write_clip  # noqa: E402


def group(source_id: str) -> str:
    return source_id.split("__user_turn_")[0]


def select(lang, offset, number, excluded):
    pool = candidates(lang, offset)
    chosen = []
    random.Random(offset).shuffle(pool)
    for label in ("hold", "eot"):
        options = [
            r
            for r in pool
            if r["span"]["label"] == label
            and 600 <= r["pause_ms"]
            and (label == "eot" or r["pause_ms"] <= 1400)
        ]
        for t in range(number):
            available = [r for r in options if group(r["id"]) not in excluded]
            if not available:
                break
            target = 1100 + 4000 * (t + 0.5) / number
            row = min(available, key=lambda r: abs(r["duration_ms"] - target))
            chosen.append(row)
            excluded.add(group(row["id"]))
    return chosen


def main():
    seen = {
        group(json.loads(line)["metadata"]["row"])
        for name in ("hf", "holdout")
        for line in (ROOT / name / "manifest.jsonl").read_text().splitlines()
    }
    with ThreadPoolExecutor(max_workers=4) as executor:
        for name, offset, count in (("extra", 160, 6), ("test", 240, 5)):
            directory = ROOT / name
            directory.mkdir(exist_ok=True, parents=True)
            out = directory / "manifest.jsonl"
            if out.exists():
                seen.update(
                    group(json.loads(line)["metadata"]["row"])
                    for line in out.read_text().splitlines()
                )
                print("Cached", name, flush=True)
                continue
            groups = list(
                executor.map(
                    lambda lang, offset=offset, count=count: select(
                        lang, offset, count, seen.copy()
                    ),
                    LANGUAGES,
                )
            )
            examples = []
            for lang, batch in zip(LANGUAGES, groups, strict=True):
                print(name, lang, len(batch), flush=True)
                for row in batch:
                    key = group(row["id"])
                    if key in seen:
                        raise ValueError(f"Duplicate recording {key}")
                    seen.add(key)
                    examples.append(row)
            records = list(
                executor.map(lambda row, directory=directory: write_clip(directory, row), examples)
            )
            tmp = out.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in records))
            tmp.replace(out)


if __name__ == "__main__":
    main()
