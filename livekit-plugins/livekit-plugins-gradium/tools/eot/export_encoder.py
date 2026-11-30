"""Export the Whisper-tiny encoder used by the acoustic model (`stt_v2/acoustic.py`).

    python tools/eot/export_encoder.py

Writes `stt_v2/weights/whisper-tiny-encoder-8s-int8.onnx`: the `openai/whisper-tiny`
encoder (MIT) for an 8 s window (its first 400 positional embeddings), followed by the
pooling the head reads (mean of the last 100 encoder frames, i.e. 2 s, then of the last
25, 0.5 s), with int8 dynamic quantization of the weights. Then checks it against the
PyTorch model on dataset turns and prints the cost of one call on one thread.

Needs PyTorch, transformers and onnx on top of the README environment:

    uv run --no-sync --with torch --with transformers --with onnx --with onnxscript \\
      --with onnxruntime --with pandas --with pyarrow --with librosa --with soundfile \\
      python -I livekit-plugins/livekit-plugins-gradium/tools/eot/export_encoder.py

A new file changes the embeddings: every weights file records the SHA-256 of the encoder
its head was trained on, and the plugin refuses to fuse with another one. Retrain the
acoustic part (`train.py export`) after re-exporting.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from common import import_harness, iter_rows  # noqa: E402

from livekit.plugins.gradium.stt_v2 import acoustic  # noqa: E402

MODEL = "openai/whisper-tiny"
POSITIONS = acoustic.WINDOW_SAMPLES // acoustic.SAMPLE_RATE * 50  # 50 encoder frames per s


def build() -> Any:
    import torch
    from transformers import WhisperModel

    encoder = WhisperModel.from_pretrained(MODEL).encoder.eval()

    class Pooled(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = encoder
            self.pos = torch.nn.Parameter(
                encoder.embed_positions.weight[:POSITIONS].detach().clone(), requires_grad=False
            )

        def forward(self, mel: torch.Tensor) -> torch.Tensor:
            x = torch.nn.functional.gelu(self.enc.conv1(mel))
            x = torch.nn.functional.gelu(self.enc.conv2(x)).permute(0, 2, 1) + self.pos
            for layer in self.enc.layers:
                out = layer(x, attention_mask=None)
                x = out[0] if isinstance(out, tuple) else out
            x = self.enc.layer_norm(x)
            return torch.cat([x[:, -100:].mean(1), x[:, -25:].mean(1)], dim=-1)

    return Pooled().eval()


def main() -> None:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = build()
    out = acoustic.ENCODER_FILE
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / "fp32.onnx"
        mel = torch.from_numpy(acoustic.log_mel(np.zeros(acoustic.SAMPLE_RATE, np.int16)))
        torch.onnx.export(
            model,
            (mel,),
            str(fp32),
            input_names=["mel"],
            output_names=["embedding"],
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(str(fp32), str(out), weight_type=QuantType.QInt8)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), sha256 {acoustic.file_sha256(out)}")

    import_harness()
    from eot_harness.streaming_stt import prepare_pcm16_audio

    encoder = acoustic.load_encoder(out)
    cosines, costs = [], []
    for i, row in enumerate(iter_rows("en", ["id", "audio"])):
        if i == 40:
            break
        pcm = np.frombuffer(prepare_pcm16_audio(row, sample_rate=acoustic.SAMPLE_RATE)[0], np.int16)
        t0 = time.perf_counter()
        got = encoder.embed(pcm)
        costs.append(time.perf_counter() - t0)
        with torch.no_grad():
            ref = model(torch.from_numpy(acoustic.log_mel(pcm))).numpy().ravel()
        cosines.append(float(ref @ got / np.linalg.norm(ref) / np.linalg.norm(got)))
    ms = np.asarray(costs[5:]) * 1000
    print(
        f"int8 against PyTorch fp32 on 40 English turns: cosine min {min(cosines):.4f}; "
        f"one call, one thread: median {np.median(ms):.1f} ms, p99 {np.percentile(ms, 99):.1f} ms"
    )


if __name__ == "__main__":
    main()
