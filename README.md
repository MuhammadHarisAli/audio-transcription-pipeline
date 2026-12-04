# Audio Transcription Pipeline

A lightweight Python transcription pipeline using `ffmpeg` and `faster-whisper` with per-segment timestamps, format normalization, long-audio chunking, CLI support, and a FastAPI job interface.

## Prerequisites
- Python 3.10+
- `ffmpeg` and `ffprobe` installed and available on `PATH`

## Setup
```bash
pip install -r requirements.txt
```

## CLI Usage
```bash
# Mock output (no audio file or model inference needed)
python cli.py --mock

# Transcribe a real audio file
python cli.py path/to/recording.mp3 --model base
```

## API Usage
```bash
uvicorn api:app --reload
```

Submit a job:
```bash
curl -X POST "[http://127.0.0.1:8000/v1/transcriptions](http://127.0.0.1:8000/v1/transcriptions)" -F "file=@recording.mp3"
```

Check status & fetch result:
```bash
curl "[http://127.0.0.1:8000/v1/transcriptions/](http://127.0.0.1:8000/v1/transcriptions/)<job_id>"
curl "[http://127.0.0.1:8000/v1/transcriptions/](http://127.0.0.1:8000/v1/transcriptions/)<job_id>/result"
```

## Design Notes
- **Format handling:** All inputs are normalized via FFmpeg to 16 kHz, mono, 16-bit PCM WAV before transcription.
- **Long audio:** Files are processed in fixed windows with a short overlap, Voice Activity Detection (`vad_filter=True`), timestamp offset shifting, and boundary deduplication.
- **Production upgrades:** Replace the in-memory `JOBS` dictionary with Redis/PostgreSQL and move background tasks to a dedicated worker pool (such as Celery or RQ) with object storage for uploads.