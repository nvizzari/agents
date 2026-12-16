"""Generate controlled overlaps without sending private conversations to any service."""

import asyncio
import fcntl
import json
import os
import wave
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from scipy.signal import resample_poly

from livekit.agents.utils import http_context
from livekit.plugins import gradium

# Two acknowledgements, a request to stop and a longer correction in each language.
PROMPTS = {
    "en": ("Mm-hmm.", "Yeah.", "Stop!", "Hang on, that's not the right address."),
    "fr": ("Hum hum.", "Oui.", "Arrête !", "Attends, ce n'est pas la bonne adresse."),
    "es": ("Ajá.", "Sí.", "¡Para!", "Espera, esa no es la dirección correcta."),
    "de": ("Mhm.", "Ja.", "Stopp!", "Warte, das ist die falsche Adresse."),
    "pt": ("Uhum.", "Sim.", "Pare!", "Espera, esse não é o endereço certo."),
}


async def main():
    load_dotenv(os.getenv("REECALL_ENV") or None)
    root = Path(os.getenv("EVAL_DIR", "/tmp/reecall-eval")) / "overlap"
    root.mkdir(exist_ok=True, parents=True)
    lock = (root.parent / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    personas = json.loads((Path(os.environ["DEMO_APPS"]) / "life-companion/agent.json").read_text())
    slots = asyncio.Semaphore(4)

    async def create(lang, index, phrase):
        name = f"{lang}-{index}"
        path = root / f"{name}.wav"
        if not path.exists():
            if index == 4:
                # A repeatable 140 ms burst of broadband noise at an audible level.
                data = (
                    np.random.default_rng(len(name) + ord(lang[0]))
                    .normal(0, 1700, 2240)
                    .astype("<i2")
                )
            else:
                async with (
                    slots,
                    gradium.TTS(voice_id=personas["languages"][lang]["voice"]) as voice,
                ):
                    audio = b"".join(
                        [bytes(ev.frame.data) async for ev in voice.synthesize(phrase)]
                    )
                data = (
                    resample_poly(np.frombuffer(audio, "<i2").astype(float), 1, 3)
                    .clip(-32768, 32767)
                    .astype("<i2")
                )
                active = np.where(np.abs(data.astype(float)) > 350)[0]
                if not len(active):
                    raise ValueError(f"No speech in {name}")
                data = data[max(0, active[0] - 640) : active[-1] + 641]
            with wave.open(str(path.with_suffix(".tmp")), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", ""))
                out.writeframes(data.tobytes())
            path.with_suffix(".tmp").replace(path)
        with wave.open(str(path)) as clip:
            length = clip.getnframes() / 16
        return {
            "id": name,
            "wav": str(path.resolve()),
            "language": lang,
            "label": ("noise" if index == 4 else "backchannel" if index < 2 else "interrupt"),
            "start_ms": 0,
            "end_ms": length,
        }

    async with http_context.open():
        rows = await asyncio.gather(
            *(
                create(lang, i, text)
                for lang, prompts in PROMPTS.items()
                for i, text in enumerate((*prompts, ""))
            )
        )
    tmp = root / "manifest.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))

    tmp.replace(root / "manifest.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
