from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".mp4", ".webm"}


@dataclass
class TranscriptSegment:
    segment_id: int
    start: float
    end: float
    text: str


class AudioTranscriptionPipeline:
    """Normalizes audio via FFmpeg, chunks long recordings, and transcribes with timestamps."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        chunk_sec: float = 300.0,
        overlap_sec: float = 2.0,
    ) -> None:
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.chunk_sec = chunk_sec
        self.overlap_sec = overlap_sec

    def validate_input(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        if file_path.stat().st_size == 0:
            raise ValueError(f"Audio file is empty: {file_path}")
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

    def normalize_to_wav(self, src: Path, dst: Path) -> None:
        """Convert any supported audio/video input to 16 kHz mono 16-bit PCM WAV."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise ValueError(f"FFmpeg decode failed: {proc.stderr.strip()}")

    def get_duration_seconds(self, wav_path: Path) -> float:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(wav_path),
        ]
        out = subprocess.check_output(cmd, text=True).strip()
        return float(out)

    def extract_chunk(self, wav_path: Path, start: float, duration: float, out_path: Path) -> None:
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(wav_path),
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg chunking failed: {proc.stderr.strip()}")

    def transcribe(self, file_path: str | Path, language: str | None = None) -> dict[str, Any]:
        src = Path(file_path)
        self.validate_input(src)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            normalized_wav = tmp / "normalized.wav"
            self.normalize_to_wav(src, normalized_wav)

            total_duration = self.get_duration_seconds(normalized_wav)
            step = max(1.0, self.chunk_sec - self.overlap_sec)
            total_chunks = max(1, math.ceil(max(0.0, total_duration - self.overlap_sec) / step))

            segments: list[dict[str, Any]] = []
            detected_language: str | None = language

            for idx in range(total_chunks):
                offset = idx * step
                if offset >= total_duration:
                    break

                dur = min(self.chunk_sec, total_duration - offset)
                chunk_wav = tmp / f"chunk_{idx}.wav"
                self.extract_chunk(normalized_wav, offset, dur, chunk_wav)

                raw_segments, info = self.model.transcribe(
                    str(chunk_wav),
                    language=language,
                    vad_filter=True,
                )
                if not detected_language and getattr(info, "language", None):
                    detected_language = info.language

                raw_segments = list(raw_segments)
                overlap_duration = max(0.0, self.chunk_sec - step)
                overlap_duplicates: set[str] = set()
                if idx > 0 and overlap_duration:
                    prior_texts = {segment["text"].casefold() for segment in segments}
                    overlap_duplicates = {
                        seg.text.strip().casefold()
                        for seg in raw_segments
                        if seg.text.strip()
                        and seg.start < overlap_duration
                        and seg.text.strip().casefold() in prior_texts
                    }

                last_chunk_text: str | None = None
                for seg in raw_segments:
                    text = seg.text.strip()
                    if not text:
                        continue

                    normalized_text = text.casefold()
                    if normalized_text in overlap_duplicates:
                        continue
                    if normalized_text == last_chunk_text:
                        continue

                    start = round(offset + seg.start, 2)
                    end = round(offset + seg.end, 2)

                    if segments and start < segments[-1]["end"]:
                        if normalized_text == segments[-1]["text"].casefold():
                            continue
                        start = segments[-1]["end"]

                    segments.append(
                        asdict(
                            TranscriptSegment(
                                segment_id=len(segments),
                                start=start,
                                end=max(end, round(start + 0.1, 2)),
                                text=text,
                            )
                        )
                    )
                    last_chunk_text = normalized_text

            return {
                "file_name": src.name,
                "language": detected_language,
                "duration_seconds": round(total_duration, 2),
                "segments": segments,
                "full_text": " ".join(s["text"] for s in segments),
            }


def mock_transcription_output(file_name: str = "sample_meeting.mp3") -> dict[str, Any]:
    """Return realistic sample output for downstream testing without running ASR."""
    return {
        "file_name": file_name,
        "language": "en",
        "duration_seconds": 15.2,
        "segments": [
            {"segment_id": 0, "start": 0.0, "end": 4.5, "text": "Welcome everyone, let's review the pipeline."},
            {"segment_id": 1, "start": 4.5, "end": 10.1, "text": "We normalize audio to 16 kHz mono WAV before chunking."},
            {"segment_id": 2, "start": 10.1, "end": 15.2, "text": "Each segment includes start and end timestamps for downstream use."},
        ],
        "full_text": (
            "Welcome everyone, let's review the pipeline. "
            "We normalize audio to 16 kHz mono WAV before chunking. "
            "Each segment includes start and end timestamps for downstream use."
        ),
    }