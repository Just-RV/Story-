"""One-command pipeline runner for 3D Stick-Figure YouTube Shorts / Reels."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from lib.audio import DEFAULT_VOICE, generate_voice_and_timestamps
from lib.captions import burn_and_mix, generate_ass
from lib.compiler import compile_and_render


def _compute_tts_hash(script_text: str, voice: str, rate: str, force_whisper: bool) -> str:
    payload = json.dumps(
        {
            "text": " ".join(script_text.split()),
            "voice": voice,
            "rate": rate,
            "force_whisper": force_whisper,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_pipeline(
    script_path: str | Path,
    spec_path: str | Path,
    config_path: str | Path = "config.json",
    out_mp4: str | Path = "out/final.mp4",
    music_path: str | Path | None = None,
    preview: bool = False,
    max_seconds: float | None = None,
    force_tts: bool = False,
    force_whisper: bool = False,
) -> dict:
    """Execute voice/timestamps (cached), Blender scene render, ASS captions, and final mix."""
    t_total0 = time.perf_counter()

    cfg_file = Path(config_path).resolve()
    script_file = Path(script_path).resolve()
    spec_file = Path(spec_path).resolve()
    out_file = Path(out_mp4).resolve()

    config = json.loads(cfg_file.read_text(encoding="utf-8"))
    spec = json.loads(spec_file.read_text(encoding="utf-8"))

    build_dir = _PROJECT_ROOT / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    narration_mp3 = build_dir / "narration.mp3"
    words_json = build_dir / "words.json"
    tts_cache_json = build_dir / "tts_cache.json"
    silent_mp4 = build_dir / "silent.mp4"
    captions_ass = build_dir / "captions.ass"
    frames_dir = build_dir / "frames"

    voice = str(spec.get("voice", DEFAULT_VOICE))
    rate = str(spec.get("voice_rate", "+0%"))
    script_text = script_file.read_text(encoding="utf-8")
    tts_hash = _compute_tts_hash(script_text, voice, rate, force_whisper)

    # Stage 1: Voice + word timestamps (with input-hash caching)
    t_voice0 = time.perf_counter()
    cache_valid = False
    if (
        not force_tts
        and tts_cache_json.exists()
        and narration_mp3.exists()
        and narration_mp3.stat().st_size > 0
        and words_json.exists()
        and words_json.stat().st_size > 0
    ):
        try:
            cached = json.loads(tts_cache_json.read_text(encoding="utf-8"))
            cache_valid = cached.get("hash") == tts_hash
        except Exception:
            cache_valid = False

    if cache_valid:
        words_data = json.loads(words_json.read_text(encoding="utf-8"))
        print(
            f"[1/3 Voice] CACHE HIT — reusing {narration_mp3.name} & {words_json.name} "
            f"({words_data.get('word_count')} words, {words_data.get('duration')}s)"
        )
    else:
        print(f"[1/3 Voice] Synthesizing narration ({voice}) & extracting word timestamps...")
        words_data = generate_voice_and_timestamps(
            script_file,
            audio_out=narration_mp3,
            words_out=words_json,
            voice=voice,
            rate=rate,
            force_whisper=force_whisper,
        )
        tts_cache_json.write_text(
            json.dumps(
                {
                    "hash": tts_hash,
                    "voice": voice,
                    "rate": rate,
                    "source": words_data.get("source"),
                    "duration": words_data.get("duration"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    voice_sec = round(time.perf_counter() - t_voice0, 2)

    # Stage 2: Scene compile + headless Blender render + silent MP4
    mode_label = "PREVIEW" if preview else "FULL"
    print(f"[2/3 Render] Compiling scene & rendering ({mode_label})...")
    render_res = compile_and_render(
        spec_file,
        words_path=words_json,
        config_path=cfg_file,
        out_mp4=silent_mp4,
        frames_dir=frames_dir,
        preview=preview,
        max_seconds=max_seconds,
    )

    # Stage 3: ASS captions + audio mix + burn-in
    t_mix0 = time.perf_counter()
    print("[3/3 Finish] Generating ASS captions & mixing final MP4...")
    generate_ass(
        words_json,
        keywords=spec.get("keywords", []),
        out_ass=captions_ass,
    )
    fps = int(spec.get("fps", config.get("fps", 30)))
    ffmpeg_path = config.get("ffmpeg_path", "ffmpeg")
    burn_and_mix(
        silent_mp4,
        narration_mp3,
        captions_ass,
        out_mp4=out_file,
        music_path=music_path,
        ffmpeg_path=ffmpeg_path,
        fps=fps,
        preview=preview,
    )
    mix_sec = round(time.perf_counter() - t_mix0, 2)
    total_sec = round(time.perf_counter() - t_total0, 2)

    print(
        f"DONE in {total_sec:.2f}s "
        f"(voice={voice_sec:.2f}s, render={render_res['render_seconds']:.2f}s, mix={mix_sec:.2f}s) "
        f"-> {out_file}"
    )
    return {
        "out_mp4": str(out_file),
        "voice_cached": cache_valid,
        "voice_seconds": voice_sec,
        "render_seconds": render_res["render_seconds"],
        "frame_count": render_res["frame_count"],
        "mix_seconds": mix_sec,
        "total_seconds": total_sec,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a 9:16 stylized animated Short from script + spec.")
    parser.add_argument("script", help="Path to narration script .txt file.")
    parser.add_argument("--spec", required=True, help="Path to scene spec .json file.")
    parser.add_argument("--config", default="config.json", help="Path to config.json.")
    parser.add_argument("--out", default="out/final.mp4", help="Output final MP4 path.")
    parser.add_argument("--music", default=None, help="Optional background music file (mixed at -20 dB, ducked).")
    parser.add_argument("--preview", action="store_true", help="Render fast 540x960 preview instead of full 1080x1920.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Cap render length in seconds (for quick tests).")
    parser.add_argument("--force-tts", action="store_true", help="Ignore TTS cache and regenerate voiceover.")
    parser.add_argument("--force-whisper", action="store_true", help="Force faster-whisper alignment.")
    args = parser.parse_args()

    run_pipeline(
        args.script,
        args.spec,
        config_path=args.config,
        out_mp4=args.out,
        music_path=args.music,
        preview=bool(args.preview),
        max_seconds=args.max_seconds,
        force_tts=bool(args.force_tts),
        force_whisper=bool(args.force_whisper),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
