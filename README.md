# 3D World + Stick Figure Shorts Pipeline

Automated headless pipeline that turns a short narration script into a 9:16 (`1080x1920`, `30fps`) YouTube Short / Instagram Reel with a stylized low-poly 3D Blender world, code-generated 3D stick-figure characters, Edge TTS voiceover, and burned-in ASS captions.

---

## Quick Start

1. **Verify tools, `.venv` packages, and RTX GPU rendering:**

```powershell
.\.venv\Scripts\python.exe doctor.py
```

2. **Render a fast preview (`540x960`):**

```powershell
.\.venv\Scripts\python.exe build.py scripts/example.txt --spec specs/example.json --preview
```

3. **Render a full production Short (`1080x1920`, `30fps`):**

```powershell
.\.venv\Scripts\python.exe build.py scripts/example.txt --spec specs/example.json
```

4. **Optional background music (automatically mixed at `-20 dB` and ducked under narration):**

```powershell
.\.venv\Scripts\python.exe build.py scripts/example.txt --spec specs/example.json --music path/to/music.mp3
```

Other useful flags on `build.py`:
- `--out out/custom.mp4` — custom output video path
- `--max-seconds 10` — render only the first `N` seconds
- `--force-tts` — bypass the `build/tts_cache.json` cache and regenerate narration
- `--force-whisper` — force `faster-whisper` word-level timestamp alignment

---

## Project Layout

```text
config.json          # Blender path, EEVEE engine, preview/full resolution & samples
doctor.py            # Environment + headless RTX EEVEE render verification
build.py             # One-command pipeline runner (TTS cache -> Blender -> ASS + mix)
requirements.txt     # edge-tts, faster-whisper, numpy, Pillow
lib/
  stickman.py        # 3D stickman rig, faces, hats/scarf/props, blinking & lip-flap
  world.py           # Low-poly 3D set builder & named anchor empties
  camera.py          # Track-to camera rig & push_in / orbit / pan moves
  audio.py           # Edge TTS narration + WordBoundary & faster-whisper fallback
  compiler.py        # Spec + words.json -> Blender keyframes -> silent MP4
  captions.py        # YT/IG-safe ASS subtitle generator + FFmpeg burn & audio mix
scripts/             # Story narration text files
specs/               # Scene choreography JSON specs
build/               # Cached TTS audio, words.json, captions.ass, frames, silent.mp4
out/                 # Final rendered MP4 shorts and checkpoint images
```

---

## How to Add a New Character

1. **In a spec (`specs/my_story.json`):** Add an entry to `"characters"` referencing any named anchor in the set:

```json
{
  "name": "explorer",
  "color": "#4ECDC4",
  "anchor": "right_spot",
  "hat": { "type": "beanie", "color": "#2C3E50", "accent": "#F2C14E" },
  "scarf": false,
  "turn_z": 12,
  "talk": false
}
```

- Supported `hat` values: `"cap"`, `"tophat"`, `"beanie"`, or `{"type": "...", "color": "#...", "accent": "#..."}`.
- `scarf`: `true`, `false`, or a hex color string like `"#E05A47"`.
- `talk`: `true` enables automatic word-synced mouth animation during narration.
- `prop`: optional `"hammer"` with `"prop_start"` / `"prop_end"` seconds.

2. **To add new hats or props in code:** Add a branch inside `_add_hat()` or a new `attach_*()` helper in `lib/stickman.py` using `bmesh` primitives and `make_toon_material()`.

---

## How to Add a New Set

Open `lib/world.py`:

1. Create a builder branch inside `build_set(name="your_set", ...)` (or extract a helper function `_build_your_set(col)`).
2. Keep meshes low-poly with `make_toon_material()` and avoid heavy 3D volumetrics so renders stay fast on 6 GB VRAM.
3. Place ground surfaces at `z = 0.0` where characters stand, and register named anchor empties using `_create_anchor(name, (x, y, z), anchor_type="spot" | "camera")`:
   - Stage anchors (`"spot"`): e.g. `left_spot`, `platform_center`, `right_spot`
   - Camera anchors (`"camera"`): `camera_start`, `camera_end`, `camera_focus`
4. Test the new set layout with:

```powershell
& "D:\Programs\Blender\blender.exe" --factory-startup -b -P lib\world.py -- --test-render "D:\Clipping\Blender story\out\your_set_test.png" --set your_set
```

---

## How to Add a New Script & Spec

1. Write a 15–35 second hook-first narration in `scripts/my_story.txt`.
2. Create `specs/my_story.json`:
   - `"set"`: `"station"` (or your new set name)
   - `"voice"`: Edge TTS voice ID (e.g. `"en-US-GuyNeural"`, `"en-US-JennyNeural"`)
   - `"keywords"`: words highlighted in yellow inside the burned-in ASS captions
   - `"camera"`: list of `push_in`, `orbit`, or `pan` moves using named anchors
   - `"actions"`: word-triggered (`"at_word"` + optional `"occurrence"`) or `"at_time"` events with `"pose"` (`idle`, `wave`, `point`, `point_l`, `nod`, `shrug`, `swing`), `"face"` (`[eyes, mouth]`), and/or `"move_to"` anchor
   - `"cards"`: upper-third HUD `"title"` cards and `"badge"` popups (kept clear of lower-third captions and YT/IG safe zones)
3. Preview fast first, then render full quality:

```powershell
.\.venv\Scripts\python.exe build.py scripts/my_story.txt --spec specs/my_story.json --preview
.\.venv\Scripts\python.exe build.py scripts/my_story.txt --spec specs/my_story.json
```
