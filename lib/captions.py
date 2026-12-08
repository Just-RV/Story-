"""ASS subtitle generator and FFmpeg caption-burn + audio-mix module."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from lib.audio import clean_token


ASS_HEADER = """[Script Info]
Title: Shorts Captions
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Calibri,98,&H00FFFFFF,&H003BD4FF,&H000D1016,&H88000000,-1,0,0,0,100,100,0,0,1,7,3,2,90,130,410,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cs."""
    total_cs = max(0, round(float(seconds) * 100))
    cs = total_cs % 100
    total_sec = total_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours}:{minutes:02d}:{sec:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def _chunk_words(words: list[dict], max_words: int = 3, max_chars: int = 18) -> list[list[dict]]:
    """Group timed words into punchy 1-3 word caption beats respecting punctuation."""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    cur_chars = 0

    for item in words:
        w = str(item.get("word", "")).strip()
        if not w:
            continue
        would_exceed_words = len(cur) >= max_words
        would_exceed_chars = cur and (cur_chars + 1 + len(w) > max_chars)
        big_pause = cur and (float(item["start"]) - float(cur[-1]["end"]) > 0.35)

        if would_exceed_words or would_exceed_chars or big_pause:
            chunks.append(cur)
            cur = []
            cur_chars = 0

        cur.append(item)
        cur_chars += (1 if cur_chars else 0) + len(w)

        if w.endswith((".", "!", "?", ",")):
            chunks.append(cur)
            cur = []
            cur_chars = 0

    if cur:
        chunks.append(cur)
    return chunks


def generate_ass(
    words_path: str | Path,
    keywords: list[str] | None = None,
    out_ass: str | Path = "build/captions.ass",
    max_words: int = 3,
) -> Path:
    """Generate a styled .ass subtitle file from words.json with yellow keywords."""
    words_data = json.loads(Path(words_path).read_text(encoding="utf-8"))
    words = words_data.get("words", [])
    kw_set = {clean_token(k) for k in (keywords or []) if clean_token(k)}

    chunks = _chunk_words(words, max_words=max_words, max_chars=18)
    lines: list[str] = [ASS_HEADER.rstrip()]

    for idx, chunk in enumerate(chunks):
        start_t = max(0.0, float(chunk[0]["start"]) - 0.02)
        raw_end = float(chunk[-1]["end"]) + 0.10
        if idx + 1 < len(chunks):
            next_start = float(chunks[idx + 1][0]["start"]) - 0.02
            end_t = min(raw_end, max(start_t + 0.08, next_start))
        else:
            end_t = raw_end

        styled_tokens: list[str] = []
        for item in chunk:
            tok = _escape_ass_text(str(item["word"]).strip())
            tok_clean = item.get("clean") or clean_token(tok)
            if tok_clean in kw_set:
                styled_tokens.append(r"{\c&H003BD4FF&}" + tok + r"{\c&H00FFFFFF&}")
            else:
                styled_tokens.append(tok)

        anim = r"{\fscx92\fscy92\t(0,65,\fscx104\fscy104)\t(65,130,\fscx100\fscy100)}"
        body = anim + " ".join(styled_tokens)
        lines.append(
            f"Dialogue: 0,{_format_ass_time(start_t)},{_format_ass_time(end_t)},Default,,0,0,0,,{body}"
        )

    ass_file = Path(out_ass).resolve()
    ass_file.parent.mkdir(parents=True, exist_ok=True)
    ass_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ass_file


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a Windows or POSIX path for ffmpeg's ass= filter argument."""
    posix = path.resolve().as_posix()
    return posix.replace(":", r"\:").replace("'", r"\'")


def burn_and_mix(
    silent_mp4: str | Path,
    narration_mp3: str | Path,
    ass_path: str | Path,
    out_mp4: str | Path = "out/final.mp4",
    music_path: str | Path | None = None,
    ffmpeg_path: str = "ffmpeg",
    fps: int = 30,
    preview: bool = False,
) -> Path:
    """Burn ASS captions into video and mix narration (+ optional ducked music)."""
    video_in = Path(silent_mp4).resolve()
    audio_in = Path(narration_mp3).resolve()
    sub_in = Path(ass_path).resolve()
    out_file = Path(out_mp4).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    escaped_ass = _escape_ffmpeg_filter_path(sub_in)
    vf = f"ass='{escaped_ass}'"

    cmd: list[str] = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_in),
        "-i",
        str(audio_in),
    ]

    if music_path is not None and Path(music_path).exists():
        music_in = Path(music_path).resolve()
        cmd.extend(["-stream_loop", "-1", "-i", str(music_in)])
        filter_complex = (
            f"[0:v]{vf}[vout];"
            "[1:a]loudnorm=I=-14:TP=-1.5:LRA=7,asplit=2[v_main][v_sc];"
            "[2:a]volume=-20dB[music_low];"
            "[music_low][v_sc]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=350[ducked];"
            "[v_main][ducked]amix=inputs=2:duration=first:normalize=0,apad[aout]"
        )
        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
            ]
        )
    else:
        cmd.extend(
            [
                "-vf",
                vf,
                "-af",
                "loudnorm=I=-14:TP=-1.5:LRA=7,apad",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
            ]
        )

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast" if preview else "medium",
            "-crf",
            "20" if preview else "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_file),
        ]
    )

    subprocess.run(cmd, check=True)
    return out_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate ASS captions and burn+mix final MP4.")
    parser.add_argument("--words", default="build/words.json")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--video", default="build/silent.mp4")
    parser.add_argument("--audio", default="build/narration.mp3")
    parser.add_argument("--ass", default="build/captions.ass")
    parser.add_argument("--out", default="out/final.mp4")
    parser.add_argument("--music", default=None)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    ass_file = generate_ass(
        args.words,
        keywords=spec.get("keywords", []),
        out_ass=args.ass,
    )
    out_mp4 = burn_and_mix(
        args.video,
        args.audio,
        ass_file,
        out_mp4=args.out,
        music_path=args.music,
        fps=int(spec.get("fps", 30)),
        preview=bool(args.preview),
    )
    print(f"Captions ASS -> {ass_file}")
    print(f"Final MP4    -> {out_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
