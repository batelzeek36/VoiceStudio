"""Delivery-keeping voice conversion (RVC) on a GPU worker.

Convert's default method transcribes the source clip and re-synthesizes the
words in the target voice, so the speaker's own timing, pitch contour and
emphasis are lost. RVC (Retrieval-based Voice Conversion) instead changes the
timbre of the recording itself and keeps the delivery: the same F0 contour,
shifted by a transpose, at the same length.

RVC needs a model trained per target voice, so this runs only on a worker
whose owner has configured one. A worker opts in with three environment
variables, all required:

  OMNIVOICE_RVC_PYTHON      the Python of an Applio installation's venv
  OMNIVOICE_RVC_APPLIO_DIR  the Applio checkout (holds ``rvc/infer/infer.py``)
  OMNIVOICE_RVC_MODELS_DIR  one folder per voice model: ``model.pth`` plus an
                            optional ``model.index``; the folder name is the
                            model name the control plane links a profile to

Applio runs in its own process under its own Python (its torch and fairseq
pins conflict with VoiceStudio's), driven by ``rvc_applio_driver.py``. Nothing
here imports Applio, and a worker without the variables advertises nothing.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("omnivoice.rvc_convert")

ENGINE_ID = "rvc"
OPERATION = "convert"

#: Model names cross the wire as part of a model id, so they are a closed,
#: path-free vocabulary: a name can never climb out of the models folder.
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

#: Conversion defaults. They match the settings the voice models shipped with
#: this feature were auditioned at, so the app renders what was approved.
DEFAULT_INDEX_RATE = 0.5
DEFAULT_PROTECT = 0.33
DEFAULT_VOLUME_ENVELOPE = 0.25
DEFAULT_SEED = 1

#: Automatic transpose: semitones that put the source's median pitch on the
#: target reference's median pitch, rounded to 0.1 and clamped. Deep targets
#: may go a full octave down; upward shifts past half an octave turn speech
#: thin and are rarely what a reference implies.
TRANSPOSE_MIN = -12.0
TRANSPOSE_MAX = 6.0

_DRIVER = Path(__file__).with_name("rvc_applio_driver.py")


@dataclass(frozen=True)
class RvcConfig:
    python: str
    applio_dir: str
    models_dir: str


class RvcError(RuntimeError):
    """A conversion that cannot succeed as asked; ``code`` classifies it."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def config() -> Optional[RvcConfig]:
    """This worker's RVC installation, or None when it has not opted in."""
    python = os.environ.get("OMNIVOICE_RVC_PYTHON", "").strip()
    applio = os.environ.get("OMNIVOICE_RVC_APPLIO_DIR", "").strip()
    models = os.environ.get("OMNIVOICE_RVC_MODELS_DIR", "").strip()
    if not (python and applio and models):
        return None
    if not os.path.isfile(python) or not os.access(python, os.X_OK):
        logger.warning("OMNIVOICE_RVC_PYTHON is not an executable file: %r", python)
        return None
    if not os.path.isfile(os.path.join(applio, "rvc", "infer", "infer.py")):
        logger.warning("OMNIVOICE_RVC_APPLIO_DIR has no rvc/infer/infer.py: %r", applio)
        return None
    if not os.path.isdir(models):
        logger.warning("OMNIVOICE_RVC_MODELS_DIR is not a folder: %r", models)
        return None
    return RvcConfig(python=python, applio_dir=applio, models_dir=models)


def model_id(name: str) -> str:
    return f"{ENGINE_ID}:{name}"


def model_name(model_id_or_name: str) -> str:
    """The bare model name from ``rvc:<name>`` (or a bare name), validated."""
    name = model_id_or_name.split(":", 1)[1] if model_id_or_name.startswith(f"{ENGINE_ID}:") else model_id_or_name
    if not MODEL_NAME_RE.match(name or ""):
        raise RvcError("INVALID_MODEL", f"'{model_id_or_name}' is not a valid RVC model name.")
    return name


def list_models(cfg: Optional[RvcConfig] = None) -> list[str]:
    """Names of the complete models in the models folder, sorted."""
    cfg = cfg or config()
    if cfg is None:
        return []
    names = []
    try:
        entries = sorted(os.listdir(cfg.models_dir))
    except OSError:
        logger.warning("Cannot list RVC models in %s", cfg.models_dir, exc_info=True)
        return []
    for name in entries:
        if MODEL_NAME_RE.match(name) and os.path.isfile(
            os.path.join(cfg.models_dir, name, "model.pth")
        ):
            names.append(name)
    return names


def model_files(cfg: RvcConfig, name: str) -> tuple[str, str]:
    """(model.pth, model.index or "") for *name*, or RvcError MODEL_MISSING."""
    folder = os.path.join(cfg.models_dir, model_name(name))
    pth = os.path.join(folder, "model.pth")
    if not os.path.isfile(pth):
        raise RvcError("MODEL_MISSING", f"This worker has no RVC voice model named '{name}'.")
    index = os.path.join(folder, "model.index")
    return pth, (index if os.path.isfile(index) else "")


def clamp_transpose(semitones: float) -> float:
    return round(max(TRANSPOSE_MIN, min(TRANSPOSE_MAX, float(semitones))), 1)


def convert(
    *,
    source: str,
    output: str,
    model: str,
    reference: Optional[str] = None,
    pitch: Optional[float] = None,
    index_rate: float = DEFAULT_INDEX_RATE,
    protect: float = DEFAULT_PROTECT,
    volume_envelope: float = DEFAULT_VOLUME_ENVELOPE,
    seed: int = DEFAULT_SEED,
    timeout: float = 600.0,
    cfg: Optional[RvcConfig] = None,
) -> dict:
    """Convert *source* into *model*'s voice, writing a WAV to *output*.

    ``pitch`` is the transpose in semitones. When None it is derived from the
    medians of *source* and *reference* (the target voice's own sample), which
    is what keeps a high or low target from sounding pitched by the speaker.
    Returns the driver's report (``pitch`` used, ``seconds``).
    """
    cfg = cfg or config()
    if cfg is None:
        raise RvcError("RVC_UNAVAILABLE", "RVC voice conversion is not set up on this worker.")
    pth, index = model_files(cfg, model)
    if pitch is None and not reference:
        raise RvcError(
            "INVALID_TASK_PARAMS",
            "Automatic transpose needs the target voice's reference sample.",
        )
    job = {
        "applio_dir": cfg.applio_dir,
        "source": source,
        "output": output,
        "model": pth,
        "index": index,
        "reference": reference or "",
        "pitch": None if pitch is None else clamp_transpose(pitch),
        "transpose_min": TRANSPOSE_MIN,
        "transpose_max": TRANSPOSE_MAX,
        "index_rate": float(index_rate),
        "protect": float(protect),
        "volume_envelope": float(volume_envelope),
        "seed": int(seed),
    }
    with tempfile.TemporaryDirectory(prefix="rvc-job-") as work:
        job_path = os.path.join(work, "job.json")
        report_path = os.path.join(work, "report.json")
        job["report"] = report_path
        with open(job_path, "w", encoding="utf-8") as handle:
            json.dump(job, handle)
        try:
            completed = subprocess.run(
                [cfg.python, "-I", str(_DRIVER), job_path],
                cwd=cfg.applio_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RvcError(
                "EXECUTION_TIMEOUT", f"RVC conversion exceeded {timeout:g}s."
            ) from exc
        if completed.returncode != 0 or not os.path.isfile(output):
            tail = (completed.stderr or completed.stdout or "").strip().splitlines()[-6:]
            logger.warning("RVC driver failed (rc=%s): %s", completed.returncode, "\n".join(tail))
            raise RvcError(
                "RVC_FAILED",
                "RVC conversion failed on this worker: " + (tail[-1] if tail else "no output"),
            )
        try:
            with open(report_path, encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError):
            return {}


def capabilities(*, backend: str = "", free_memory_bytes: int = 0) -> list[dict]:
    """One protocol capability per installed model, or [] when not set up.

    Each model is its own ``model_id`` so the scheduler can only hand a
    conversion to a worker that actually holds that voice.
    """
    cfg = config()
    if cfg is None:
        return []
    return [
        {
            "engine": ENGINE_ID,
            "model_id": model_id(name),
            "display_name": f"RVC {name}",
            "operations": [OPERATION],
            "supported": True,
            "installed": True,
            "downloaded": True,
            "repo_ids": [],
            "resident": False,
            "min_memory_bytes": 0,
            "precision": "",
            "backend": backend,
            "free_memory_bytes": free_memory_bytes,
            "derived_concurrency": 1,
            "cpu_fallback": False,
        }
        for name in list_models(cfg)
    ]


__all__ = [
    "ENGINE_ID", "OPERATION", "RvcConfig", "RvcError", "capabilities", "clamp_transpose",
    "config", "convert", "list_models", "model_files", "model_id", "model_name",
]

if __name__ == "__main__":  # pragma: no cover - manual check on a worker
    print(json.dumps({"config": bool(config()), "models": list_models()}), file=sys.stdout)
