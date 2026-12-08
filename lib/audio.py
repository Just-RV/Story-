"""Narration synthesis via Edge TTS with word timestamps and faster-whisper fallback."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
from pathlib import Path


DEFAULT_VOICE = "en-US-GuyNeural"
TICKS_PER_SECOND = 10_000_000.0


def clean_token(word: str) -> str:
    """Normalize a word for case-insensitive trigger matching."""
    return re.sub(r"[^\w']", "", word.strip().lower()).strip("'")


def probe_audio_duration(audio_path: Path, ffprobe_path: str = "ffprobe") -> float:
    """Measure exact audio duration in seconds via ffprobe."""
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return round(float(proc.stdout.strip()), 3)


def _align_word_punctuation(script_text: str, raw_words: list[dict]) -> list[dict]:
    """Preserve script punctuation on Edge TTS words where tokens align cleanly."""
    script_tokens = script_text.split()
    if len(script_tokens) == len(raw_words):
        aligned = []
        for tok, w in zip(script_tokens, raw_words):
            if clean_token(tok) == clean_token(w["word"]):
                aligned.append({**w, "word": tok, "clean": clean_token(tok)})
            else:
                aligned.append(w)
        return aligned
    return raw_words


async def _synthesize_edge_tts(
    text: str,
    audio_out: Path,
    voice: str,
    rate: str,
    boundary: str = "WordBoundary",
) -> list[dict]:
    import edge_tts

    communicate = edge_tts.Communicate(
        text,
        voice=voice,
        rate=rate,
        boundary=boundary,
    )
    words: list[dict] = []
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    with audio_out.open("wb") as f:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                f.write(chunk["data"])
            elif ctype == "WordBoundary":
                word_text = str(chunk.get("text", "")).strip()
                if not word_text:
                    continue
                start = float(chunk["offset"]) / TICKS_PER_SECOND
                dur = max(0.04, float(chunk["duration"]) / TICKS_PER_SECOND)
                parts = word_text.split()
                if len(parts) == 1:
                    words.append(
                        {
                            "word": word_text,
                            "clean": clean_token(word_text),
                            "start": round(start, 3),
                            "end": round(start + dur, 3),
                        }
                    )
                else:
                    weights = [max(1, len(p)) for p in parts]
                    total_w = sum(weights)
                    cur = start
                    for p, w_len in zip(parts, weights):
                        part_dur = dur * (w_len / total_w)
                        words.append(
                            {
                                "word": p,
                                "clean": clean_token(p),
                                "start": round(cur, 3),
                                "end": round(cur + max(0.04, part_dur), 3),
                            }
                        )
                        cur += part_dur
    return words


def _transcribe_faster_whisper(audio_path: Path, model_size: str = "small") -> list[dict]:
    """Fallback word-level timestamp extraction using faster-whisper."""
    from faster_whisper import WhisperModel

    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
        segments, _ = model.transcribe(str(audio_path), word_timestamps=True)
        seg_list = list(segments)
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(audio_path), word_timestamps=True)
        seg_list = list(segments)

    words: list[dict] = []
    for seg in seg_list:
        for w in getattr(seg, "words", []) or []:
            token = str(w.word).strip()
            if not token:
                continue
            words.append(
                {
                    "word": token,
                    "clean": clean_token(token),
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                }
            )
    return words


def generate_voice_and_timestamps(
    script_path: str | Path,
    audio_out: str | Path = "build/narration.mp3",
    words_out: str | Path = "build/words.json",
    voice: str = DEFAULT_VOICE,
    rate: str = "+0%",
    ffprobe_path: str = "ffprobe",
    force_whisper: bool = False,
) -> dict:
    """Synthesize narration audio and export word-level timestamps JSON."""
    script_file = Path(script_path).resolve()
    text = " ".join(script_file.read_text(encoding="utf-8").split())
    if not text:
        raise ValueError(f"Script file is empty: {script_file}")

    audio_file = Path(audio_out).resolve()
    words_file = Path(words_out).resolve()
    words_file.parent.mkdir(parents=True, exist_ok=True)

    source = "edge-tts"
    words: list[dict] = []
    try:
        words = asyncio.run(
            _synthesize_edge_tts(text, audio_file, voice=voice, rate=rate, boundary="WordBoundary")
        )
    except Exception:
        words = []

    if not audio_file.exists() or audio_file.stat().st_size == 0:
        asyncio.run(
            _synthesize_edge_tts(text, audio_file, voice=voice, rate=rate, boundary="SentenceBoundary")
        )

    if not audio_file.exists() or audio_file.stat().st_size == 0:
        raise RuntimeError(f"Edge TTS failed to write audio to {audio_file}")

    if force_whisper or not words:
        source = "faster-whisper"
        words = _transcribe_faster_whisper(audio_file)
        if not words:
            raise RuntimeError("Both Edge TTS WordBoundary and faster-whisper produced zero word timestamps.")
    else:
        words = _align_word_punctuation(text, words)

    duration = probe_audio_duration(audio_file, ffprobe_path=ffprobe_path)
    payload = {
        "script_path": str(script_file),
        "audio_path": str(audio_file),
        "voice": voice,
        "rate": rate,
        "source": source,
        "duration": duration,
        "word_count": len(words),
        "text": text,
        "words": words,
    }
    words_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def print_word_table(payload: dict, limit: int = 10) -> None:
    """Print a clean formatted table of word timestamps and total duration."""
    print(f"Source  : {payload['source']} (voice={payload['voice']})")
    print(f"Duration: {payload['duration']:.3f}s | Words: {payload['word_count']}")
    print(f"{'#':>3}  {'Word':<18}  {'Start (s)':>9}  {'End (s)':>9}")
    print("-" * 46)
    for idx, item in enumerate(payload["words"][:limit], start=1):
        print(f"{idx:>3}  {item['word']:<18}  {item['start']:>9.3f}  {item['end']:>9.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Edge TTS narration and word timestamps.")
    parser.add_argument("script", help="Path to input story script text file.")
    parser.add_argument("--audio", default="build/narration.mp3")
    parser.add_argument("--words", default="build/words.json")
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--rate", default="+0%")
    parser.add_argument("--force-whisper", action="store_true")
    args = parser.parse_args()

    payload = generate_voice_and_timestamps(
        args.script,
        audio_out=args.audio,
        words_out=args.words,
        voice=args.voice,
        rate=args.rate,
        force_whisper=args.force_whisper,
    )
    print_word_table(payload, limit=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
