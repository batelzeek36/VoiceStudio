"""Convert's delivery-keeping method: RVC on a GPU worker.

Contract under test (Applio, the scheduler and the worker are stubbed; no GPU):
  * a worker opts in only with all three OMNIVOICE_RVC_* variables valid, and
    then advertises one ``rvc:<model>`` capability per complete model folder,
    for the ``convert`` operation only;
  * model names are a closed, path-free vocabulary;
  * the runner drives the Applio driver as a subprocess under Applio's own
    Python and classifies its failures;
  * the worker executor's ``convert`` handler returns a marked WAV and maps
    a missing model to a capability error (another worker may hold it);
  * ``convert`` is a remote operation with its own deadline class;
  * POST /convert mode=rvc dispatches remote only, never falls back to this
    machine, and refuses unlinked voices, local targets and absent models;
  * GET/PUT/DELETE /convert/voices manage the profile -> model links.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import stat
import subprocess
import uuid
import wave

import pytest

os.environ.setdefault("OMNIVOICE_MODEL", "test")
os.environ.setdefault("OMNIVOICE_DISABLE_FILE_LOG", "1")


def _wav_bytes(seconds: float = 0.5, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


@pytest.fixture()
def rvc_install(tmp_path, monkeypatch):
    """A fake Applio install: an executable python, the infer module, models."""
    python = tmp_path / "venv" / "python"
    python.parent.mkdir()
    python.write_text("#!/bin/sh\n")
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    applio = tmp_path / "Applio"
    (applio / "rvc" / "infer").mkdir(parents=True)
    (applio / "rvc" / "infer" / "infer.py").write_text("")
    models = tmp_path / "models"
    for name in ("nb-q-y12", "nb-q-y11"):
        (models / name).mkdir(parents=True)
        (models / name / "model.pth").write_bytes(b"pth")
    (models / "nb-q-y12" / "model.index").write_bytes(b"idx")
    (models / "half-trained").mkdir()  # no model.pth yet
    (models / "bad name!").mkdir()
    (models / "bad name!" / "model.pth").write_bytes(b"pth")
    monkeypatch.setenv("OMNIVOICE_RVC_PYTHON", str(python))
    monkeypatch.setenv("OMNIVOICE_RVC_APPLIO_DIR", str(applio))
    monkeypatch.setenv("OMNIVOICE_RVC_MODELS_DIR", str(models))
    return {"python": str(python), "applio": str(applio), "models": str(models)}


# ── services.rvc_convert ─────────────────────────────────────────────────────


def test_config_requires_all_three_variables(rvc_install, monkeypatch):
    from services import rvc_convert

    assert rvc_convert.config() is not None
    monkeypatch.delenv("OMNIVOICE_RVC_MODELS_DIR")
    assert rvc_convert.config() is None
    assert rvc_convert.capabilities() == []


def test_config_rejects_an_applio_dir_without_the_infer_module(rvc_install, monkeypatch, tmp_path):
    from services import rvc_convert

    monkeypatch.setenv("OMNIVOICE_RVC_APPLIO_DIR", str(tmp_path))
    assert rvc_convert.config() is None


def test_lists_only_complete_validly_named_models(rvc_install):
    from services import rvc_convert

    assert rvc_convert.list_models() == ["nb-q-y11", "nb-q-y12"]


@pytest.mark.parametrize("bad", ["../etc", "a/b", "", "rvc:", ".hidden", "x" * 65])
def test_model_names_are_path_free(bad):
    from services import rvc_convert

    with pytest.raises(rvc_convert.RvcError):
        rvc_convert.model_name(bad)
    assert rvc_convert.model_name("rvc:nb-q-y12") == "nb-q-y12"


def test_capabilities_advertise_one_convert_model_each(rvc_install):
    from services import rvc_convert

    caps = rvc_convert.capabilities(backend="cuda", free_memory_bytes=5)
    assert [c["model_id"] for c in caps] == ["rvc:nb-q-y11", "rvc:nb-q-y12"]
    assert all(c["engine"] == "rvc" and c["operations"] == ["convert"] for c in caps)
    assert all(c["downloaded"] and c["installed"] and c["derived_concurrency"] == 1 for c in caps)


def test_worker_discovery_includes_rvc_models(rvc_install, monkeypatch):
    from services import tts_backend
    from worker import capabilities

    monkeypatch.setattr(tts_backend, "list_backends", lambda: [])
    found = capabilities.discover()
    assert {c["model_id"] for c in found} == {"rvc:nb-q-y11", "rvc:nb-q-y12"}


def _fake_driver(writes_output=True, returncode=0, pitch=-0.7, record=None):
    def run(argv, **kw):
        job = json.load(open(argv[-1], encoding="utf-8"))
        if record is not None:
            record.append({"argv": argv, "kw": kw, "job": job})
        if writes_output:
            with open(job["output"], "wb") as handle:
                handle.write(_wav_bytes())
            with open(job["report"], "w", encoding="utf-8") as handle:
                json.dump({"pitch": job["pitch"] if job["pitch"] is not None else pitch,
                           "seconds": 1.0}, handle)
        return subprocess.CompletedProcess(argv, returncode, stdout="", stderr="boom")

    return run


def test_convert_runs_the_driver_under_applios_python(rvc_install, monkeypatch, tmp_path):
    from services import rvc_convert

    calls: list = []
    monkeypatch.setattr(rvc_convert.subprocess, "run", _fake_driver(record=calls))
    out = tmp_path / "out.wav"
    report = rvc_convert.convert(
        source="src.wav", output=str(out), model="nb-q-y12", pitch=-30,
    )
    assert out.is_file() and report["pitch"] == -12.0  # clamped
    (call,) = calls
    assert call["argv"][0] == rvc_install["python"] and call["argv"][1] == "-I"
    assert call["argv"][2].endswith("rvc_applio_driver.py")
    assert call["kw"]["cwd"] == rvc_install["applio"]
    job = call["job"]
    assert job["model"].endswith("nb-q-y12/model.pth") and job["index"].endswith("model.index")
    assert (job["index_rate"], job["protect"], job["volume_envelope"], job["seed"]) == (0.5, 0.33, 0.25, 1)


def test_convert_derives_the_transpose_from_the_reference(rvc_install, monkeypatch, tmp_path):
    from services import rvc_convert

    calls: list = []
    monkeypatch.setattr(rvc_convert.subprocess, "run", _fake_driver(record=calls))
    report = rvc_convert.convert(
        source="src.wav", output=str(tmp_path / "o.wav"), model="nb-q-y11", reference="ref.wav",
    )
    assert calls[0]["job"]["pitch"] is None and calls[0]["job"]["reference"] == "ref.wav"
    assert calls[0]["job"]["index"] == ""  # y11 ships no index
    assert report["pitch"] == -0.7


def test_convert_needs_a_reference_for_automatic_transpose(rvc_install, tmp_path):
    from services import rvc_convert

    with pytest.raises(rvc_convert.RvcError) as exc:
        rvc_convert.convert(source="s.wav", output=str(tmp_path / "o.wav"), model="nb-q-y12")
    assert exc.value.code == "INVALID_TASK_PARAMS"


@pytest.mark.parametrize(
    "runner, code",
    [
        (_fake_driver(writes_output=False, returncode=1), "RVC_FAILED"),
        (None, "EXECUTION_TIMEOUT"),
    ],
)
def test_convert_classifies_driver_failures(rvc_install, monkeypatch, tmp_path, runner, code):
    from services import rvc_convert

    def timeout(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw.get("timeout"))

    monkeypatch.setattr(rvc_convert.subprocess, "run", runner or timeout)
    with pytest.raises(rvc_convert.RvcError) as exc:
        rvc_convert.convert(source="s.wav", output=str(tmp_path / "o.wav"), model="nb-q-y12", pitch=0)
    assert exc.value.code == code


def test_convert_reports_a_missing_model(rvc_install, tmp_path):
    from services import rvc_convert

    with pytest.raises(rvc_convert.RvcError) as exc:
        rvc_convert.convert(source="s.wav", output=str(tmp_path / "o.wav"), model="half-trained", pitch=0)
    assert exc.value.code == "MODEL_MISSING"


# ── worker: routing, deadlines, executor ─────────────────────────────────────


def test_convert_is_a_remote_operation_with_its_own_deadlines():
    from worker import deadlines, routing

    assert "convert" in routing.REMOTE_OPERATIONS
    assert deadlines.Operation.coerce("convert") is deadlines.Operation.CONVERT
    short = deadlines.for_task("convert", input_seconds=10).execution_seconds
    long = deadlines.for_task("convert", input_seconds=3600).execution_seconds  # past the floor
    assert long > short


class _Assignment:
    class _Deadlines:
        model_load_seconds = 60
        execution_seconds = 120

    def __init__(self, params: dict, model_id: str = "rvc:nb-q-y12") -> None:
        self.operation = "convert"
        self.engine = "rvc"
        self.model_id = model_id
        self.params_json = json.dumps(params)
        self.deadlines = self._Deadlines()
        self.inputs = []


def test_executor_converts_and_returns_a_marked_wav(rvc_install, monkeypatch, tmp_path):
    from services import rvc_convert
    from worker import executor as executor_mod

    marked: list = []
    monkeypatch.setattr(rvc_convert.subprocess, "run", _fake_driver())
    monkeypatch.setattr(
        executor_mod, "_mark", lambda audio, rate, params: marked.append(params) or audio,
    )
    source = tmp_path / "source.wav"
    source.write_bytes(_wav_bytes())
    result = asyncio.run(executor_mod.TaskExecutor().execute(
        _Assignment({"source_audio": str(source), "pitch": -0.9, "watermark": True}),
    ))
    assert result["payload"][:4] == b"RIFF"
    assert result["meta"]["sample_rate"] == 16000
    assert result["meta"]["transpose_semitones"] == -0.9
    assert marked and marked[0]["watermark"] is True


def test_executor_refuses_a_task_without_a_source(rvc_install):
    from worker.errors import ErrorClass
    from worker.executor import TaskExecutor, TaskFailure

    with pytest.raises(TaskFailure) as exc:
        asyncio.run(TaskExecutor().execute(_Assignment({"pitch": 0})))
    assert exc.value.error.code == "INVALID_TASK_PARAMS"
    assert exc.value.error.error_class is ErrorClass.TERMINAL


def test_executor_maps_a_missing_model_to_a_capability_error(rvc_install, tmp_path):
    from worker.errors import ErrorClass
    from worker.executor import TaskExecutor, TaskFailure

    source = tmp_path / "source.wav"
    source.write_bytes(_wav_bytes())
    with pytest.raises(TaskFailure) as exc:
        asyncio.run(TaskExecutor().execute(
            _Assignment({"source_audio": str(source), "pitch": 0}, model_id="rvc:half-trained"),
        ))
    assert exc.value.error.code == "MODEL_MISSING"
    assert exc.value.error.error_class is ErrorClass.CAPABILITY


# ── control plane: POST /convert mode=rvc and the voice links ────────────────


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient
    from main import app

    return TestClient(app, client=("127.0.0.1", 50000))


@pytest.fixture()
def profile(tmp_path, monkeypatch):
    from core.db import db_conn, init_db
    from services import rvc_links

    init_db()
    monkeypatch.setattr(rvc_links, "DATA_DIR", str(tmp_path))
    pid = f"vp-rvc-{uuid.uuid4().hex[:8]}"
    with db_conn() as conn:
        conn.execute(
            "INSERT INTO voice_profiles (id, name, kind, ref_audio_path, ref_text, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (pid, "Community Voice", "clone", "rvc-ref.wav", "words", 0.0),
        )
    yield pid
    from core.config import OUTPUTS_DIR

    with db_conn() as conn:
        takes = [r["audio_path"] for r in conn.execute(
            "SELECT audio_path FROM generation_history WHERE profile_id=?", (pid,)).fetchall()]
        conn.execute("DELETE FROM generation_history WHERE profile_id=?", (pid,))
        conn.execute("DELETE FROM voice_profiles WHERE id=?", (pid,))
    for name in takes:
        if name:
            try:
                os.remove(os.path.join(OUTPUTS_DIR, os.path.basename(name)))
            except OSError:
                pass


def _post(client, pid, mode="rvc"):
    return client.post(
        "/convert",
        data={"profile_id": pid, "mode": mode},
        files={"audio": ("source.wav", _wav_bytes(), "audio/wav")},
    )


def _route_remote(monkeypatch, *, advertised=("rvc:nb-q-y12",), remote=True):
    from services import gpu_gateway
    from worker.routing import Decision

    decision = Decision(remote=remote, worker_id="5d657677f120" if remote else None,
                        label="MAINGEAR" if remote else "Local",
                        reason="chosen" if remote else "no remote worker is selected")
    monkeypatch.setattr(gpu_gateway, "decide", lambda op, **kw: decision)

    async def status(engine=None, *, decision=None, op="tts", control_plane=None):
        return {"remote": remote, "label": "MAINGEAR",
                "models": [{"engine": "rvc", "model_id": m, "operations": ["convert"]} for m in advertised]}

    monkeypatch.setattr(gpu_gateway, "status", status)
    return decision


def _committed(call, tmp_path):
    """What ``gpu_gateway.run`` returns for this call once a worker commits a WAV.

    Goes through the gateway's real decoding rule, so a call whose artifact
    would come back as a raw ``RemoteResult`` (the 2026-12-07 live failure:
    "cannot unpack non-iterable RemoteResult object") fails here too.
    """
    from services import gpu_gateway

    artifact = tmp_path / "committed.wav"
    artifact.write_bytes(_wav_bytes())
    result = gpu_gateway.RemoteResult(
        task_id="t1", worker_id="5d657677f120", worker_label="MAINGEAR", path=str(artifact),
    )
    decoder = gpu_gateway.decoder_for(call)
    return decoder(result) if decoder else result


def test_remote_convert_decodes_to_audio_like_tts():
    from services import gpu_gateway, rvc_convert

    call = gpu_gateway.RemoteCall(engine=rvc_convert.ENGINE_ID, operation=rvc_convert.OPERATION)
    assert gpu_gateway.decoder_for(call) is gpu_gateway.decode_audio_artifact
    assert rvc_convert.OPERATION in gpu_gateway.AUDIO_OPERATIONS


def test_rvc_convert_dispatches_remote_only(client, monkeypatch, profile, tmp_path):
    from services import gpu_gateway, rvc_links

    rvc_links.put(profile, rvc_links.RvcLink(model="nb-q-y12", pitch=-0.9))
    _route_remote(monkeypatch)
    seen: dict = {}

    async def run(op, *, local, remote=None, decision=None, **kw):
        seen.update(op=op, remote=remote, local=local)
        assert os.path.isfile(remote.params["source_audio"])  # staged before dispatch
        return _committed(remote, tmp_path)

    monkeypatch.setattr(gpu_gateway, "run", run)
    res = _post(client, profile)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["mode"] == "rvc" and body["text"] == ""
    assert body["duration_s"] == pytest.approx(0.5, abs=0.05)
    call = seen["remote"]
    assert (seen["op"], call.engine, call.operation, call.model_id) == ("convert", "rvc", "convert", "rvc:nb-q-y12")
    assert call.params["pitch"] == -0.9 and "ref_audio" not in call.params
    # The local branch never renders: it can only refuse.
    with pytest.raises(gpu_gateway.RemoteJobFailed):
        seen["local"].fn()

    from core.db import db_conn
    with db_conn() as conn:
        row = conn.execute("SELECT mode FROM generation_history WHERE id=?", (body["id"],)).fetchone()
    assert row["mode"] == "convert"


def test_rvc_convert_sends_the_reference_for_automatic_transpose(
    client, monkeypatch, profile, tmp_path,
):
    from core.config import VOICES_DIR
    from services import gpu_gateway, rvc_links

    rvc_links.put(profile, rvc_links.RvcLink(model="nb-q-y12"))
    _route_remote(monkeypatch)
    seen: dict = {}

    async def run(op, *, local, remote=None, decision=None, **kw):
        seen["params"] = remote.params
        return _committed(remote, tmp_path)

    monkeypatch.setattr(gpu_gateway, "run", run)
    assert _post(client, profile).status_code == 200
    assert seen["params"]["pitch"] is None
    assert seen["params"]["ref_audio"] == os.path.join(VOICES_DIR, "rvc-ref.wav")


def test_rvc_convert_refuses_an_unlinked_voice(client, monkeypatch, profile):
    _route_remote(monkeypatch)
    res = _post(client, profile)
    assert res.status_code == 400 and "no RVC model" in res.json()["detail"]


def test_rvc_convert_refuses_a_local_target(client, monkeypatch, profile):
    from services import rvc_links

    rvc_links.put(profile, rvc_links.RvcLink(model="nb-q-y12"))
    _route_remote(monkeypatch, remote=False)
    res = _post(client, profile)
    assert res.status_code == 409 and "GPU worker" in res.json()["detail"]


def test_rvc_convert_refuses_a_model_the_worker_lacks(client, monkeypatch, profile):
    from services import rvc_links

    rvc_links.put(profile, rvc_links.RvcLink(model="nb-q-y3"))
    _route_remote(monkeypatch, advertised=("rvc:nb-q-y12",))
    res = _post(client, profile)
    assert res.status_code == 409 and "still be training" in res.json()["detail"]


def test_convert_rejects_an_unknown_mode(client, profile):
    assert _post(client, profile, mode="magic").status_code == 422


def test_voice_links_round_trip(client, monkeypatch, profile):
    _route_remote(monkeypatch, advertised=("rvc:nb-q-y12",))
    assert client.put(f"/convert/voices/{profile}", json={"model": "nb-q-y12", "pitch": -0.9}).status_code == 200
    voices = client.get("/convert/voices").json()
    assert voices["target"] == "MAINGEAR"
    assert {"profile_id": profile, "model": "nb-q-y12", "pitch": -0.9, "available": True} in voices["voices"]

    assert client.put(f"/convert/voices/{profile}", json={"model": "nb-q-y3"}).status_code == 200
    (entry,) = [v for v in client.get("/convert/voices").json()["voices"] if v["profile_id"] == profile]
    assert entry["available"] is False  # linked, but the worker does not hold it yet

    assert client.put(f"/convert/voices/{profile}", json={"model": "../x"}).status_code == 422
    assert client.put(f"/convert/voices/{profile}", json={"model": "ok", "pitch": 40}).status_code == 422
    assert client.put("/convert/voices/no-such-profile", json={"model": "ok"}).status_code == 404
    assert client.delete(f"/convert/voices/{profile}").status_code == 200
    assert client.delete(f"/convert/voices/{profile}").status_code == 404


def test_voice_links_skip_malformed_entries(tmp_path, monkeypatch):
    from services import rvc_links

    monkeypatch.setattr(rvc_links, "DATA_DIR", str(tmp_path))
    (tmp_path / "rvc_voice_links.json").write_text(json.dumps({
        "good": {"model": "nb-q-y12", "pitch": None},
        "bad-name": {"model": "../../etc"},
        "bad-pitch": {"model": "x", "pitch": 99},
        "": {"model": "x"},
    }))
    assert list(rvc_links.load()) == ["good"]
