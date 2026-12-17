# Audio Transcription Pipeline

![Python Tests](https://github.com/MuhammadHarisAli/audio-transcription-pipeline/actions/workflows/tests.yml/badge.svg)

A modular, production-oriented Python speech-to-text transcription pipeline powered by **`ffmpeg`**, **`faster-whisper`** (CTranslate2), and **`FastAPI`**. It validates incoming media, normalizes arbitrary audio/video formats upfront, chunks long recordings with boundary overlap and Voice Activity Detection (VAD), outputs structured segment-level timestamps, and exposes both a Command-Line Interface (CLI) and an asynchronous REST API.

---

## Table of Contents

1. [Overview & Key Features](#overview--key-features)
2. [System Architecture & Engineering Decisions](#system-architecture--engineering-decisions)
   - [1. Accepting & Validating Audio Files](#1-accepting--validating-audio-files)
   - [2. Transcribing Spoken Language to Text](#2-transcribing-spoken-language-to-text)
   - [3. Segment-Level Timestamps & Output Schema](#3-segment-level-timestamps--output-schema)
   - [4. Handling Multiple Audio & Video Formats](#4-handling-multiple-audio--video-formats)
   - [5. Processing Long Audio Files (Chunking, Overlap & VAD)](#5-processing-long-audio-files-chunking-overlap--vad)
   - [6. Handling Concurrent Uploads](#6-handling-concurrent-uploads)
   - [7. Retrying & Recovering Failed Transcriptions](#7-retrying--recovering-failed-transcriptions)
   - [8. Exposing the Pipeline as a REST API](#8-exposing-the-pipeline-as-a-rest-api)
3. [Repository Structure](#repository-structure)
4. [Prerequisites & Setup](#prerequisites--setup)
5. [Configuration (`.env.example`)](#configuration-envexample)
6. [CLI Usage](#cli-usage)
7. [API Usage & Endpoints](#api-usage--endpoints)
8. [Docker Deployment](#docker-deployment)
9. [Running Tests & GitHub Actions CI](#running-tests--github-actions-ci)
10. [Production Scaling Roadmap](#production-scaling-roadmap)
11. [Git & GitHub Workflow](#git--github-workflow)
12. [License](#license)

---

## Overview & Key Features

- **Format-Agnostic Ingestion:** Accepts `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.mp4`, and `.webm` files and normalizes them via FFmpeg into **16 kHz, mono, 16-bit PCM WAV**.
- **Long-Recording Support:** Splits lengthy recordings into configurable time windows (`CHUNK_SECONDS`) with boundary overlap (`OVERLAP_SECONDS`), timestamp offset shifting, and duplicate boundary text suppression.
- **Voice Activity Detection (VAD):** Uses `faster-whisper`'s built-in VAD filtering (`vad_filter=True`) to skip non-speech silence and reduce hallucinations.
- **Timestamped JSON Output:** Produces clean, deterministic JSON containing detected language, total duration, segment-indexed `start`/`end` timestamps, and full concatenated transcript text.
- **Dual Interfaces (CLI + Async API):** Run directly from the command line (including a `--mock` mode that requires no audio file or model download) or serve over HTTP via FastAPI with background job polling.
- **Containerized & CI-Tested:** Ships with a `Dockerfile` (including `ffmpeg`), `.env.example`, `.gitignore`, `pytest` unit/API tests, and a GitHub Actions workflow.

---

## System Architecture & Engineering Decisions

### 1. Accepting & Validating Audio Files
- Both the CLI (`pipeline.py`) and HTTP upload endpoint (`api.py`) validate inputs at the boundary before invoking FFmpeg or loading audio into the model:
  - Confirms the file exists and is a regular file (CLI).
  - Rejects empty (`0`-byte) uploads immediately.
  - Enforces an explicit allowlist of supported extensions (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.mp4`, `.webm`).
- Failing fast on invalid inputs prevents wasted CPU/GPU cycles and avoids cryptic downstream decoder tracebacks.

### 2. Transcribing Spoken Language to Text
- Built on **`faster-whisper`**, a reimplementation of OpenAI's Whisper model using **CTranslate2**.
- Provides significantly faster inference and lower memory consumption than standard PyTorch Whisper, supporting quantized `int8` execution on CPU as well as `float16` acceleration on CUDA GPUs.
- Runs locally with zero external API keys and allows switching model sizes (`tiny`, `base`, `small`, `medium`, `large-v3`) depending on latency vs. accuracy requirements.

### 3. Segment-Level Timestamps & Output Schema
- Every transcription returns a structured JSON payload with per-segment `start` and `end` timestamps (in seconds, rounded to two decimal places):

```json
{
  "file_name": "sample_meeting.mp3",
  "language": "en",
  "duration_seconds": 15.2,
  "segments": [
    {
      "segment_id": 0,
      "start": 0.0,
      "end": 4.5,
      "text": "Welcome everyone, let's review the pipeline."
    },
    {
      "segment_id": 1,
      "start": 4.5,
      "end": 10.1,
      "text": "We normalize audio to 16 kHz mono WAV before chunking."
    },
    {
      "segment_id": 2,
      "start": 10.1,
      "end": 15.2,
      "text": "Each segment includes start and end timestamps for downstream use."
    }
  ],
  "full_text": "Welcome everyone, let's review the pipeline. We normalize audio to 16 kHz mono WAV before chunking. Each segment includes start and end timestamps for downstream use."
}
```

- Preserving segment timestamps enables downstream search indexing, UI audio/video seek jumps, SRT/VTT subtitle generation, and timestamp-grounded LLM summarization.

### 4. Handling Multiple Audio & Video Formats
- Real-world uploads arrive in diverse containers, sample rates, channel layouts, and bitrates (e.g., 44.1 kHz stereo MP3, AAC M4A, Opus WebM, or MP4 screen recordings).
- Every input is converted upfront via FFmpeg:
  ```bash
  ffmpeg -y -i <input> -vn -ac 1 -ar 16000 -c:a pcm_s16le normalized.wav
  ```
  - `-vn` strips any video stream so video containers like `.mp4` or `.webm` transcribe cleanly.
  - `-ac 1 -ar 16000 -c:a pcm_s16le` guarantees the exact 16 kHz mono PCM format expected by Whisper.
- If FFmpeg exits with a non-zero status (e.g., corrupted file header), the pipeline raises a descriptive `ValueError` immediately.

### 5. Processing Long Audio Files (Chunking, Overlap & VAD)
- Passing multi-hour files directly into ASR risks high peak memory usage and makes failure recovery expensive.
- The pipeline probes total duration with `ffprobe` and slices the normalized WAV into fixed windows (`CHUNK_SECONDS`, default `300s`) stepping forward by `CHUNK_SECONDS - OVERLAP_SECONDS` (`298s` by default):
  1. **Boundary Overlap (`2.0s`):** Prevents words spoken right across a chunk boundary from being cut in half.
  2. **Timestamp Offset Alignment:** Each segment's local timestamp is shifted by the chunk's start offset (`offset + seg.start`, `offset + seg.end`).
  3. **Boundary Deduplication:** Segments overlapping the previous segment's end timestamp are clamped or skipped if duplicate boundary text was decoded twice.
  4. **VAD Filtering (`vad_filter=True`):** Skips silent intervals inside chunks, speeding up inference on meetings with long pauses and preventing Whisper silence hallucinations.

### 6. Handling Concurrent Uploads
- **Decouple upload ingestion from transcription:** Uploads are saved with a unique UUID `job_id` and immediately return `202 Accepted` rather than holding HTTP connections open during model inference.
- **Single model initialization per worker:** `AudioTranscriptionPipeline` loads the `WhisperModel` once at startup rather than per request, preventing repeated disk reads and memory spikes under concurrent traffic.
- **Isolated temporary workspaces:** Each transcription runs inside its own `tempfile.TemporaryDirectory()` and deletes uploaded input files in a `finally` block so concurrent jobs never overwrite each other's chunks or leak disk space.
- **Production concurrency control:** In multi-worker deployments, stream incoming request bodies directly to disk/object storage (e.g., S3) and bound worker concurrency to available CPU cores or GPU VRAM via a task queue (Celery, RQ, or SQS).

### 7. Retrying & Recovering Failed Transcriptions
- **Classify transient vs. permanent errors:**
  - *Transient errors* (network timeouts, HTTP `429`/`5xx`, temporary OOM spikes, worker restarts) should be retried with exponential backoff, jitter, and queue visibility/lease timeouts.
  - *Deterministic bad inputs* (empty files, unsupported extensions, corrupt FFmpeg headers) fail immediately and transition to `failed` with a clear error message so compute is not wasted retrying hopeless inputs.
- **Per-chunk checkpointing & idempotency:**
  - In production workers, persist chunk status (`pending`, `processing`, `completed`, `failed`) and intermediate segments in Redis or PostgreSQL keyed by `(job_id, chunk_index)`. If chunk 18 of 20 fails, a retry resumes at chunk 18 instead of re-transcribing chunks 1–17.
  - Use idempotent job keys so duplicate client retries do not spawn duplicate jobs.

### 8. Exposing the Pipeline as a REST API
- Implemented with **FastAPI** (`api.py`) using an asynchronous job pattern:
  - `POST /v1/transcriptions` validates the upload, persists the file, enqueues a background task, and returns `202 Accepted` with `job_id`, `status_url`, and `result_url`.
  - `GET /v1/transcriptions/{job_id}` reports job lifecycle state (`queued` → `processing` → `completed` or `failed`).
  - `GET /v1/transcriptions/{job_id}/result` returns the completed JSON transcript (or `409 Conflict` if still processing).
  - `GET /health` provides a lightweight liveness probe.

---

## Repository Structure

```text
audio-transcription-pipeline/
├── .github/
│   └── workflows/
│       └── tests.yml        # GitHub Actions CI workflow running pytest on push & PR
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py     # Unit tests for validation, offsets, deduplication, FFmpeg errors, and CLI
│   └── test_api.py          # FastAPI endpoint, background job, and validation tests
├── .env.example             # Sample runtime configuration variables
├── .gitignore               # Ignores virtual environments, caches, .env, and local audio files
├── Dockerfile               # Container build with Python 3.12, dependencies, and FFmpeg
├── LICENSE                  # MIT License
├── README.md                # Full project documentation
├── requirements.txt         # Python runtime and test dependencies
├── pipeline.py              # Core validation, FFmpeg normalization, chunking, Whisper ASR, and mock helper
├── cli.py                   # Command-line interface (--mock and local audio/video transcription)
└── api.py                   # FastAPI asynchronous transcription service
```

---

## Prerequisites & Setup

- **Python 3.10+**
- **`ffmpeg` and `ffprobe`** installed and available on your system `PATH`:
  - **macOS (Homebrew):** `brew install ffmpeg`
  - **Ubuntu / Debian:** `sudo apt-get update && sudo apt-get install -y ffmpeg`
  - **Windows (winget):** `winget install Gyan.FFmpeg`

### Installation

```bash
git clone [https://github.com/MuhammadHarisAli/audio-transcription-pipeline.git](https://github.com/MuhammadHarisAli/audio-transcription-pipeline.git)
cd audio-transcription-pipeline

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env
```

---

## Configuration (`.env.example`)

Copy `.env.example` to `.env` to document and customize runtime defaults:

```env
WHISPER_MODEL_SIZE=base
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
CHUNK_SECONDS=300
OVERLAP_SECONDS=2
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `WHISPER_MODEL_SIZE` | `base` | Whisper checkpoint size (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `WHISPER_DEVICE` | `cpu` | Inference hardware target (`cpu` or `cuda`) |
| `WHISPER_COMPUTE_TYPE` | `int8` | CTranslate2 quantization/precision (`int8`, `float16`, `float32`) |
| `CHUNK_SECONDS` | `300` | Duration (in seconds) of each audio chunk for long recordings |
| `OVERLAP_SECONDS` | `2` | Overlap (in seconds) between adjacent chunks to avoid clipped boundary words |

---

## CLI Usage

The CLI (`cli.py`) prints formatted JSON to `stdout` so output can be piped into `jq` or redirected to a `.json` file.

```bash
# 1. Run mock transcription (no audio file or model download required)
python cli.py --mock

# 2. Transcribe a local audio file or video file with default settings
python cli.py path/to/recording.mp3

# 3. Specify model size, compute settings, and language hint
python cli.py path/to/recording.m4a \
  --model small \
  --device cpu \
  --compute-type int8 \
  --language en > transcript.json
```

---

## API Usage & Endpoints

Start the FastAPI development server:

```bash
uvicorn api:app --reload
```

Interactive OpenAPI / Swagger documentation is automatically available at **`http://127.0.0.1:8000/docs`**.

### Endpoints

| Method | Path | Status Codes | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | `200` | Health check returning `{"status": "ok"}` |
| `POST` | `/v1/transcriptions` | `202`, `400` | Upload an audio/video file (`multipart/form-data`) and enqueue a job |
| `GET` | `/v1/transcriptions/{job_id}` | `200`, `404` | Check current job status (`queued`, `processing`, `completed`, `failed`) |
| `GET` | `/v1/transcriptions/{job_id}/result` | `200`, `404`, `409` | Retrieve the completed timestamped JSON transcript |

### End-to-End `curl` Example

```bash
# 1. Submit an audio file for transcription
