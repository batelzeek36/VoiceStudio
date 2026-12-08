"""Which voice profiles have an RVC model for delivery-keeping Convert.

RVC needs a model trained on the target voice, and the models live on a GPU
worker (``services/rvc_convert.py``), not in this app's profile table. This
registry is the link: profile id -> the worker model's name, plus an optional
fixed transpose. It is a small JSON file in the data directory rather than a
schema change, because the link is optional, sparse, and meaningless without
a worker that holds the model.

A transpose of None means "derive it per conversion" from the source clip's
and the profile's reference sample's median pitch.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from typing import Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from core.config import DATA_DIR
from services.rvc_convert import MODEL_NAME_RE, TRANSPOSE_MAX, TRANSPOSE_MIN

logger = logging.getLogger("omnivoice.rvc_links")

_LOCK = threading.Lock()
_FILENAME = "rvc_voice_links.json"


class RvcLink(BaseModel):
    model: str = Field(min_length=1, max_length=64)
    pitch: Optional[float] = Field(default=None, ge=TRANSPOSE_MIN, le=TRANSPOSE_MAX)

    @field_validator("model")
    @classmethod
    def _model_name(cls, value: str) -> str:
        if not MODEL_NAME_RE.match(value):
            raise ValueError("model must be a plain model folder name")
        return value


def _path() -> str:
    return os.path.join(str(DATA_DIR), _FILENAME)


def load() -> dict[str, RvcLink]:
    """Every valid link; malformed entries are skipped, never fatal."""
    try:
        with open(_path(), encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("Unreadable %s; treating as empty", _FILENAME, exc_info=True)
        return {}
    links: dict[str, RvcLink] = {}
    if not isinstance(raw, dict):
        return links
    for profile_id, value in raw.items():
        if not isinstance(profile_id, str) or not profile_id:
            continue
        try:
            links[profile_id] = RvcLink.model_validate(value)
        except ValidationError:
            logger.warning("Skipping invalid RVC link for profile %r", profile_id)
    return links


def get(profile_id: str) -> Optional[RvcLink]:
    return load().get(profile_id)


def _write(links: dict[str, RvcLink]) -> None:
    directory = str(DATA_DIR)
    os.makedirs(directory, exist_ok=True)
    payload = {pid: link.model_dump() for pid, link in sorted(links.items())}
    fd, tmp = tempfile.mkstemp(prefix=".rvc-links-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
        os.replace(tmp, _path())
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def put(profile_id: str, link: RvcLink) -> None:
    with _LOCK:
        links = load()
        links[profile_id] = link
        _write(links)


def remove(profile_id: str) -> bool:
    with _LOCK:
        links = load()
        if links.pop(profile_id, None) is None:
            return False
        _write(links)
        return True


__all__ = ["RvcLink", "get", "load", "put", "remove"]
