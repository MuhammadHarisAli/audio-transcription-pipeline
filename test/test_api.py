from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api as api_module
import pipeline as pipeline_module


class FakeSegment:
    def __init__(self, start: float, end: float, text: str) -> None:
        self.start = start
        self.end = end
        self.text = text


class FakeWhisperModel:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def transcribe(self, audio_path: str, language: str | None = None, vad_filter: bool = True):
        return iter([FakeSegment(0.0, 3.5, "API test transcript.")]), SimpleNamespace(language=language or "en")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(pipeline_module, "WhisperModel", FakeWhisperModel)
    fake_pipe = api_module.AudioTranscriptionPipeline()
    monkeypatch.setattr(fake_pipe, "normalize_to_wav", lambda src, dst: dst.write_bytes(b"RIFFwav"))
    monkeypatch.setattr(fake_pipe, "get_duration_seconds", lambda wav_path: 3.5)
    monkeypatch.setattr(fake_pipe, "extract_chunk", lambda wav_path, start, dur, out: out.write_bytes(b"RIFFchunk"))
    monkeypatch.setattr(api_module, "pipeline", fake_pipe)
    monkeypatch.setattr(api_module, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    api_module.JOBS.clear()
    return TestClient(api_module.app)


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_submit_and_fetch_transcription_result(client: TestClient) -> None:
    submit_res = client.post(
        "/v1/transcriptions",
        files={"file": ("meeting.mp3", b"fake-audio-bytes", "audio/mpeg")},
    )
    assert submit_res.status_code == 202
    payload = submit_res.json()
    job_id = payload["job_id"]
    assert payload["status"] == "queued"

    # Wait briefly for background task to complete
    for _ in range(20):
        status_res = client.get(f"/v1/transcriptions/{job_id}")
        assert status_res.status_code == 200
        if status_res.json()["status"] == "completed":
            break
        time.sleep(0.05)

    result_res = client.get(f"/v1/transcriptions/{job_id}/result")
    assert result_res.status_code == 200
    body = result_res.json()
    assert body["full_text"] == "API test transcript."
    assert body["segments"][0]["start"] == 0.0
    assert body["segments"][0]["end"] == 3.5


def test_reject_unsupported_format(client: TestClient) -> None:
    res = client.post(
        "/v1/transcriptions",
        files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert res.status_code == 400


def test_reject_empty_upload(client: TestClient) -> None:
    res = client.post(
        "/v1/transcriptions",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )

    assert res.status_code == 400
    assert res.json()["detail"] == "Uploaded file is empty"


def test_unknown_job_status_and_result_return_404(client: TestClient) -> None:
    status_res = client.get("/v1/transcriptions/does-not-exist")
    result_res = client.get("/v1/transcriptions/does-not-exist/result")

    assert status_res.status_code == 404
    assert status_res.json()["detail"] == "Job not found"
    assert result_res.status_code == 404
    assert result_res.json()["detail"] == "Job not found"


def test_result_returns_conflict_before_job_completion(client: TestClient) -> None:
    job_id = "queued-job"
    api_module.JOBS[job_id] = {
        "job_id": job_id,
        "status": api_module.JobStatus.QUEUED.value,
        "result": None,
        "error": None,
    }

    res = client.get(f"/v1/transcriptions/{job_id}/result")

    assert res.status_code == 409
    assert res.json()["detail"] == "Result not ready (status: queued)"


def test_failed_job_status_and_error(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_transcription(*args, **kwargs):
        raise ValueError("Audio decoding failed")

    monkeypatch.setattr(api_module.pipeline, "transcribe", fail_transcription)
    submit_res = client.post(
        "/v1/transcriptions",
        files={"file": ("broken.mp3", b"not-valid-audio", "audio/mpeg")},
    )
    job_id = submit_res.json()["job_id"]

    for _ in range(20):
        status_res = client.get(f"/v1/transcriptions/{job_id}")
        if status_res.json()["status"] == api_module.JobStatus.FAILED.value:
            break
        time.sleep(0.05)

    assert status_res.status_code == 200
    assert status_res.json()["status"] == "failed"
    assert status_res.json()["error"] == "Audio decoding failed"

    result_res = client.get(f"/v1/transcriptions/{job_id}/result")
    assert result_res.status_code == 409
    assert result_res.json()["detail"] == "Result not ready (status: failed)"


def test_submit_passes_language_to_pipeline(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def transcribe_with_language(file_path: Path, language: str | None = None):
        captured["language"] = language
        return {
            "file_name": file_path.name,
            "language": language,
            "duration_seconds": 1.0,
            "segments": [],
            "full_text": "",
        }

    monkeypatch.setattr(api_module.pipeline, "transcribe", transcribe_with_language)
    submit_res = client.post(
        "/v1/transcriptions?language=es",
        files={"file": ("spanish.wav", b"fake-audio", "audio/wav")},
    )
    job_id = submit_res.json()["job_id"]

    for _ in range(20):
        status_res = client.get(f"/v1/transcriptions/{job_id}")
        if status_res.json()["status"] == api_module.JobStatus.COMPLETED.value:
            break
        time.sleep(0.05)

    assert captured["language"] == "es"
