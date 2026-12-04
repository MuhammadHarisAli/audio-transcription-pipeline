from __future__ import annotations

import argparse
import json

from pipeline import AudioTranscriptionPipeline, mock_transcription_output


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio files into timestamped JSON.")
    parser.add_argument("audio_file", nargs="?", help="Path to audio file (WAV, MP3, M4A, etc.)")
    parser.add_argument("--model", default="base", help="Whisper model size (tiny, base, small, medium, large-v3)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Execution device")
    parser.add_argument("--compute-type", default="int8", help="CTranslate2 compute type (e.g., int8, float16)")
    parser.add_argument("--language", default=None, help="Optional ISO language code (e.g., en)")
    parser.add_argument("--mock", action="store_true", help="Print mock output without running model inference")
    args = parser.parse_args()

    if args.mock or not args.audio_file:
        print(json.dumps(mock_transcription_output(args.audio_file or "sample_meeting.mp3"), indent=2))
        return

    pipeline = AudioTranscriptionPipeline(
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
    )
    result = pipeline.transcribe(args.audio_file, language=args.language)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()