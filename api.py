from __future__ import annotations

import tempfile
import uuid
from enum import Enum
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile

from pipeline import SUPPORTED_EXTENSIONS, AudioTranscriptionPipeline

app = FastAPI(title="Audio Transcription Service", version="1.0.0")

# Initialize once at startup to avoid reloading weights per request
pipeline = AudioTranscriptionPipeline(model_size="base", device="cpu", compute_type="int8")

UPLOAD_DIR = Path(tempfile.gettempdir()) / "transcription_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


JOBS: dict[str, dict[str, Any]] = {}


def _run_job(job_id: str, file_path: Path, language: str | None) -> None:
    JOBS[job_id]["status"] = JobStatus.PROCESSING.value
    try:
        JOBS[job_id]["result"] = pipeline.transcribe(file_path, language=language)
        JOBS[job_id]["status"] = JobStatus.COMPLETED.value
    except Exception as exc:
        JOBS[job_id]["status"] = JobStatus.FAILED.value
        JOBS[job_id]["error"] = str(exc)
    finally:
        file_path.unlink(missing_ok=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/transcriptions", status_code=202)
async def submit_transcription(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    language: str | None = None,
) -> dict[str, str]:
    filename = file.filename or "audio.wav"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {ext}")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    job_id = str(uuid.uuid4())
    temp_input = UPLOAD_DIR / f"{job_id}{ext}"
    temp_input.write_bytes(content)

    JOBS[job_id] = {
        "job_id": job_id,
        "status": JobStatus.QUEUED.value,
        "result": None,
        "error": None,
    }
    background_tasks.add_task(_run_job, job_id, temp_input, language)

    return {
        "job_id": job_id,
        "status": JobStatus.QUEUED.value,
        "status_url": f"/v1/transcriptions/{job_id}",
        "result_url": f"/v1/transcriptions/{job_id}/result",
    }


@app.get("/v1/transcriptions/{job_id}")
def get_status(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job_id,
        "status": job["status"],
        "error": job["error"],
    }


@app.get("/v1/transcriptions/{job_id}/result")
def get_result(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != JobStatus.COMPLETED.value:
        raise HTTPException(status_code=409, detail=f"Result not ready (status: {job['status']})")
    return job["result"]