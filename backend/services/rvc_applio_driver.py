"""Run one RVC conversion under an Applio installation's own Python.

Invoked by ``services/rvc_convert.py`` as ``<applio python> -I this.py job.json``
with the Applio checkout as the working directory. It must not import anything
from VoiceStudio: it runs in Applio's venv, whose torch and fairseq pins differ
from the backend's.

job.json keys: applio_dir, source, output, model, index, reference, pitch
(null = derive from the medians), transpose_min, transpose_max, index_rate,
protect, volume_envelope, seed, report.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time


def _median_f0(path: str) -> float:
    """Median F0 (Hz) over voiced frames, 50-500 Hz like the audition tooling."""
    import librosa
    import numpy as np

    audio, sr = librosa.load(path, sr=16000, mono=True)
    f0, voiced, _ = librosa.pyin(audio, fmin=50.0, fmax=500.0, sr=sr, frame_length=1024)
    values = f0[np.asarray(voiced, dtype=bool) & np.isfinite(f0)]
    if values.size == 0:
        raise ValueError(f"no voiced speech found in {os.path.basename(path)}")
    return float(np.median(values))


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as handle:
        job = json.load(handle)
    pitch = job.get("pitch")
    if pitch is None:
        source_hz = _median_f0(job["source"])
        target_hz = _median_f0(job["reference"])
        pitch = 12.0 * math.log2(target_hz / source_hz)
        pitch = round(max(job["transpose_min"], min(job["transpose_max"], pitch)), 1)

    applio = job["applio_dir"]
    os.chdir(applio)
    sys.path.insert(0, applio)
    from rvc.infer.infer import VoiceConverter

    _seed(int(job.get("seed", 1)))
    started = time.time()
    VoiceConverter().convert_audio(
        audio_input_path=job["source"],
        audio_output_path=job["output"],
        model_path=job["model"],
        index_path=job.get("index") or "",
        pitch=pitch,
        f0_method="rmvpe",
        index_rate=float(job["index_rate"]),
        volume_envelope=float(job["volume_envelope"]),
        protect=float(job["protect"]),
        embedder_model="contentvec",
        export_format="WAV",
        sid=0,
    )
    if not os.path.isfile(job["output"]):
        print("Applio returned without writing the output file", file=sys.stderr)
        return 2
    with open(job["report"], "w", encoding="utf-8") as handle:
        json.dump({"pitch": pitch, "seconds": round(time.time() - started, 2)}, handle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
