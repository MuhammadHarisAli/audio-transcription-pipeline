from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import cli
import pipeline as pipeline_module
from pipeline import AudioTranscriptionPipeline, mock_transcription_output


class DummySegment:
    def __init__(self, start: float, end: float, text: str) -> None:
        self.start = start
        self.end = end
        self.text = text


class DummyWhisperModel:
    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs

    def transcribe(self, audio_path: str, language: str | None = None, vad_filter: bool = True):
        segments = [
            DummySegment(0.0, 2.5, " Hello world "),
            DummySegment(2.5, 5.0, "hello world"),
            DummySegment(5.0, 8.0, "   "),
            DummySegment(8.0, 12.0, "Second part of the call."),
        ]
        info = SimpleNamespace(language=language or "en")
        return iter(segments), info


@pytest.fixture
def fake_pipeline(monkeypatch: pytest.MonkeyPatch) -> AudioTranscriptionPipeline:
    monkeypatch.setattr(pipeline_module, "WhisperModel", DummyWhisperModel)
    inst = AudioTranscriptionPipeline(model_size="base", device="cpu", compute_type="int8", chunk_sec=10.0, overlap_sec=2.0)
    monkeypatch.setattr(inst, "normalize_to_wav", lambda src, dst: dst.write_bytes(b"RIFFfakewav"))
    monkeypatch.setattr(inst, "get_duration_seconds", lambda wav_path: 18.0)
    monkeypatch.setattr(inst, "extract_chunk", lambda wav_path, start, dur, out: out.write_bytes(b"RIFFchunk"))
    return inst


def test_validate_input_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "WhisperModel", DummyWhisperModel)
    inst = AudioTranscriptionPipeline()
    with pytest.raises(FileNotFoundError):
        inst.validate_input(tmp_path / "does_not_exist.mp3")


def test_validate_input_empty_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "WhisperModel", DummyWhisperModel)
    empty_file = tmp_path / "empty.wav"
    empty_file.write_bytes(b"")
    inst = AudioTranscriptionPipeline()
    with pytest.raises(ValueError, match="empty"):
        inst.validate_input(empty_file)


def test_validate_input_unsupported_extension(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "WhisperModel", DummyWhisperModel)
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello")
    inst = AudioTranscriptionPipeline()
    with pytest.raises(ValueError, match="Unsupported file format"):
        inst.validate_input(bad_file)


@pytest.mark.parametrize("extension", [".wav", ".MP3", ".m4a", ".ogg", ".flac", ".mp4", ".webm"])
def test_validate_input_supported_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extension: str,
) -> None:
    monkeypatch.setattr(pipeline_module, "WhisperModel", DummyWhisperModel)
    audio_file = tmp_path / f"recording{extension}"
    audio_file.write_bytes(b"audio")

    AudioTranscriptionPipeline().validate_input(audio_file)


def test_transcribe_offsets_and_deduplication(tmp_path: Path, fake_pipeline: AudioTranscriptionPipeline) -> None:
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"fake-mp3-bytes")

    result = fake_pipeline.transcribe(audio_file)

    assert result["file_name"] == "sample.mp3"
    assert result["language"] == "en"
    assert result["duration_seconds"] == 18.0
    # Chunk 0 (offset 0.0) and Chunk 1 (offset 8.0) both yield "Hello world" -> duplicate skipped
    assert len(result["segments"]) == 3
    assert result["segments"][0] == {
        "segment_id": 0,
        "start": 0.0,
        "end": 2.5,
        "text": "Hello world",
    }
    assert result["segments"][1] == {
        "segment_id": 1,
        "start": 8.0,
        "end": 12.0,
        "text": "Second part of the call.",
    }
    assert result["segments"][2]["start"] == 16.0
    assert result["segments"][2]["end"] == 20.0
    assert "Hello world Second part of the call." in result["full_text"]


def test_normalize_to_wav_raises_on_ffmpeg_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "WhisperModel", DummyWhisperModel)

    def fail_run(*args, **kwargs):
        return SimpleNamespace(returncode=1, stderr="Invalid data found when processing input")

    monkeypatch.setattr(subprocess, "run", fail_run)
    inst = AudioTranscriptionPipeline()

    with pytest.raises(ValueError, match="FFmpeg decode failed"):
        inst.normalize_to_wav(tmp_path / "corrupt.mp3", tmp_path / "out.wav")


def test_get_duration_seconds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(pipeline_module, "WhisperModel", DummyWhisperModel)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "125.75\n")
    inst = AudioTranscriptionPipeline()

    assert inst.get_duration_seconds(tmp_path / "normalized.wav") == 125.75


def test_extract_chunk_raises_on_ffmpeg_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(pipeline_module, "WhisperModel", DummyWhisperModel)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="Could not seek"),
    )
    inst = AudioTranscriptionPipeline()

    with pytest.raises(RuntimeError, match="FFmpeg chunking failed"):
        inst.extract_chunk(tmp_path / "input.wav", 10.0, 5.0, tmp_path / "chunk.wav")


def test_mock_output_uses_requested_file_name() -> None:
    result = mock_transcription_output("customer-call.m4a")

    assert result["file_name"] == "customer-call.m4a"
    assert result["language"] == "en"
    assert len(result["segments"]) == 3
    assert result["full_text"].startswith("Welcome everyone")


def test_cli_mock_flag(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["cli.py", "--mock"])
    cli.main()
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed == mock_transcription_output("sample_meeting.mp3")
