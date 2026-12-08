"""Scene compiler: builds a Blender scene from spec.json + words.json and renders frames."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from lib.audio import clean_token


def resolve_trigger_time(entry: dict, words_data: dict) -> tuple[float, str]:
    """Resolve an action or card trigger ('at_word' or 'at_time') to (seconds, label)."""
    if "at_word" in entry and entry["at_word"]:
        target = clean_token(str(entry["at_word"]))
        occurrence = int(entry.get("occurrence", 1))
        after_time = float(entry.get("after_time", -1.0))
        matches = [
            w
            for w in words_data.get("words", [])
            if w.get("clean") == target and float(w.get("start", 0.0)) >= after_time
        ]
        if len(matches) >= occurrence:
            chosen = matches[occurrence - 1]
            return float(chosen["start"]), str(entry["at_word"])
        if "at_time" in entry:
            return float(entry["at_time"]), f"fallback@{entry['at_time']}s"
        raise ValueError(
            f"Word trigger {entry['at_word']!r} (occurrence={occurrence}) not found in words.json"
        )

    if "at_time" in entry:
        return float(entry["at_time"]), f"time:{entry['at_time']:.2f}s"

    raise ValueError(f"Spec entry must include 'at_word' or 'at_time': {entry!r}")


def resolve_timeline_events(spec: dict, words_data: dict, fps: int) -> tuple[list[dict], list[dict]]:
    """Resolve all spec actions and UI cards into timestamped integer-frame events."""
    resolved_actions: list[dict] = []
    for act in spec.get("actions", []):
        t_sec, trig = resolve_trigger_time(act, words_data)
        frame = max(1, round(t_sec * fps))
        resolved_actions.append({**act, "_time": round(t_sec, 3), "_frame": frame, "_trigger": trig})
    resolved_actions.sort(key=lambda x: x["_frame"])

    resolved_cards: list[dict] = []
    for card in spec.get("cards", []):
        t_sec, trig = resolve_trigger_time(card, words_data)
        frame = max(1, round(t_sec * fps))
        resolved_cards.append({**card, "_time": round(t_sec, 3), "_frame": frame, "_trigger": trig})
    resolved_cards.sort(key=lambda x: x["_frame"])

    return resolved_actions, resolved_cards


def print_action_table(actions: list[dict], limit: int | None = None) -> None:
    """Print a table of resolved actions with trigger word, timestamp, and frame."""
    rows = actions[:limit] if limit else actions
    print(f"{'#':>2}  {'Who':<10}  {'Action':<22}  {'Trigger':<14}  {'Time (s)':>8}  {'Frame':>6}")
    print("-" * 72)
    for idx, act in enumerate(rows, start=1):
        parts = []
        if act.get("pose"):
            parts.append(f"pose={act['pose']}")
        if act.get("move_to"):
            parts.append(f"move->{act['move_to']}")
        if act.get("face"):
            parts.append(f"face={'/'.join(act['face'])}")
        summary = ", ".join(parts) or "gesture"
        if len(summary) > 22:
            summary = summary[:19] + "..."
        print(
            f"{idx:>2}  {act.get('who', '?'):<10}  {summary:<22}  "
            f"{act['_trigger']:<14}  {act['_time']:>8.3f}  {act['_frame']:>6}"
        )


def _compile_and_render_inside_blender(args: argparse.Namespace) -> None:
    """Execute inside Blender (`bpy`) to build, animate, and render the scene."""
    import bmesh
    import bpy
    from mathutils import Euler, Vector

    from lib.billboard import build_billboard_timeline, load_sprite_manifest, make_billboard_character
    from lib.camera import apply_camera_moves, create_camera_rig
    from lib.character import (
        _iter_fcurves,
        apply_preset,
        get_idle_pose,
        get_walk_pose,
        keyframe_face,
        keyframe_pose,
        make_character,
    )
    from lib.toon import make_toon_material, to_frame
    from lib.world import build_set, get_anchor

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    words_data = json.loads(Path(args.words).read_text(encoding="utf-8"))

    fps = int(spec.get("fps", config.get("fps", 30)))
    mode_cfg = config["preview"] if args.preview else config["full"]
    res_x, res_y = mode_cfg.get("resolution", spec.get("resolution", [1080, 1920]))
    samples = int(mode_cfg.get("samples", 16 if args.preview else 48))
    engine = config.get("engine", "BLENDER_EEVEE")

    total_sec = float(words_data.get("duration", 10.0)) + 0.6
    if args.max_seconds and args.max_seconds > 0:
        total_sec = min(total_sec, float(args.max_seconds))
    total_frames = max(1, round(total_sec * fps))

    # 1. Build 3D stage & golden-hour lighting (optionally driven by a scene_assets.json manifest)
    set_name = spec.get("set", "stage")
    assets_manifest = spec.get("assets_manifest")
    if assets_manifest:
        m_path = Path(assets_manifest)
        if not m_path.is_absolute():
            m_path = _PROJECT_ROOT / m_path
        assets_manifest = str(m_path)
    build_set(set_name, mist=True, clear_scene=True, assets_manifest=assets_manifest)

    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.fps = fps
    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.resolution_percentage = 100
    scene.frame_start = 1
    scene.frame_end = total_frames
    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples
        if args.preview and hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = False

    # 2. Camera rig & choreography (built before characters so billboards can Z-track MainCamera)
    cam_moves = spec.get("camera", [])
    first_from = cam_moves[0].get("from", "camera_start") if cam_moves else "camera_start"
    first_tgt = cam_moves[0].get("target_from", "camera_focus") if cam_moves else "camera_focus"
    cam_rig = create_camera_rig(
        "MainCamera",
        lens=float(spec.get("camera_lens", 34.0)),
        start_pos=first_from,
        start_target=first_tgt,
    )
    if cam_moves:
        apply_camera_moves(cam_rig, cam_moves, fps=fps)

    # 3. Resolve timeline events
    actions, cards = resolve_timeline_events(spec, words_data, fps)
    words_list = words_data.get("words", [])
    char_mode = str(spec.get("character_mode", "billboard")).lower()

    if char_mode == "billboard":
        # 2D Sprite Billboard character system inside the unchanged 3D set
        base_states = {
            "neutral", "talking", "talking_E", "talking_O", "talking_MB",
            "smiling", "happy", "surprised", "angry", "blink",
            "idle_00", "idle_01", "idle_02", "idle_03",
        }
        walk_states = {f"walk_{i:02d}" for i in range(6)}

        for idx_c, ch in enumerate(spec.get("characters", [])):
            cname = ch["name"]
            anchor_name = ch.get("anchor", "platform_center")
            anchor_pos = tuple(get_anchor(anchor_name).location)
            sprite_src = ch.get("sprites", cname)
            # Verify manifest exists; fall back only if explicitly absent
            load_sprite_manifest(sprite_src)

            ch_actions = [a for a in actions if a.get("who") == cname]
            needed_states = set(base_states)
            for a in ch_actions:
                if a.get("pose"):
                    needed_states.add(str(a["pose"]))
                if a.get("move_to"):
                    needed_states.update(walk_states)

            tz = float(ch.get("turn_z", 0.0))
            angle = str(ch.get("sprite_angle", "three_quarter" if abs(tz) >= 8.0 else "front"))
            flip_x = bool(ch.get("flip_x", angle == "three_quarter" and tz < 0.0))
            h_scale = float(ch.get("sprite_scale", 1.0))

            bb_rig = make_billboard_character(
                cname,
                sprite_src,
                position=anchor_pos,
                camera_obj=cam_rig["camera"],
                height_scale=h_scale,
                angle=angle,
                flip_x=flip_x,
                states_filter=needed_states,
            )

            talk_windows = ch.get("talk_windows")
            if talk_windows:
                ch_words = [
                    w for w in words_list
                    if any(
                        float(t0) <= 0.5 * (float(w.get("start", 0.0)) + float(w.get("end", 0.0))) <= float(t1)
                        for t0, t1 in talk_windows
                    )
                ]
                is_talk = True
            else:
                ch_words = words_list
                is_talk = bool(ch.get("talk", cname == "narrator"))

            build_billboard_timeline(
                bb_rig,
                ch_actions,
                ch_words,
                total_frames=total_frames,
                fps=fps,
                talk=is_talk,
                blink_interval_sec=3.1,
                blink_offset_sec=0.35 + idx_c * 0.9,
                get_anchor_fn=get_anchor,
            )
    else:
        # 3D stylized toon character mode (lib/character.py)
        rigs: dict[str, dict] = {}
        char_turn: dict[str, float] = {}
        char_talk: dict[str, bool] = {}

        for ch in spec.get("characters", []):
            cname = ch["name"]
            anchor_name = ch.get("anchor", "center_spot")
            anchor_pos = tuple(get_anchor(anchor_name).location)
            char_cfg = ch.get("config", cname)
            rig = make_character(char_cfg, position=anchor_pos, overrides=ch.get("overrides"))
            tz = float(ch.get("turn_z", 0.0))
            rig["root"].rotation_euler = Euler((0.0, 0.0, math.radians(tz)), "XYZ")
            keyframe_face(rig, "open", "smile", frame=1)
            keyframe_pose(rig, 1, turn_z=tz)
            rigs[cname] = rig
            char_turn[cname] = tz
            char_talk[cname] = bool(ch.get("talk", cname == "narrator"))

        last_pose_frame: dict[str, int] = {name: 1 for name in rigs}
        last_pose_name: dict[str, str] = {name: "idle" for name in rigs}

        for act in actions:
            who = act["who"]
            if who not in rigs:
                raise KeyError(f"Action references unknown character {who!r}")
            rig = rigs[who]
            f_start = act["_frame"]
            if f_start > total_frames:
                continue

            dur_sec = float(act.get("duration", 1.0))
            dur_frames = max(6, round(dur_sec * fps))

            if f_start - last_pose_frame[who] > 6:
                apply_preset(rig, last_pose_name[who], frame=f_start - 4)

            if act.get("face"):
                keyframe_face(rig, act["face"][0], act["face"][1], frame=f_start)

            if act.get("move_to"):
                target_loc = get_anchor(act["move_to"]).location.copy()
                cur_loc = rig["root"].location.copy()
                move_end = max(f_start + 6, f_start + dur_frames)

                dx = target_loc.x - cur_loc.x
                dy = target_loc.y - cur_loc.y
                walk_yaw = math.degrees(math.atan2(dx, -dy)) if (dx * dx + dy * dy) > 1e-4 else char_turn[who]

                rig["root"].location = cur_loc
                rig["root"].keyframe_insert(data_path="location", frame=f_start)
                rig["root"].rotation_euler = Euler((0.0, 0.0, math.radians(char_turn[who])), "XYZ")
                rig["root"].keyframe_insert(data_path="rotation_euler", frame=f_start)

                n_steps = max(4, min(10, (move_end - f_start) // 3))
                for s_idx in range(1, n_steps):
                    u = s_idx / n_steps
                    sf = max(1, round(f_start + u * (move_end - f_start)))
                    pose_d = get_walk_pose(u)
                    pose_d["turn_z"] = walk_yaw * 0.45 + char_turn[who] * 0.55
                    keyframe_pose(rig, sf, **pose_d)

                rig["root"].location = target_loc
                rig["root"].keyframe_insert(data_path="location", frame=move_end)
                apply_preset(rig, "idle", frame=move_end)
                rig["root"].rotation_euler = Euler((0.0, 0.0, math.radians(char_turn[who])), "XYZ")
                rig["root"].keyframe_insert(data_path="rotation_euler", frame=move_end)
                last_pose_frame[who] = move_end
                last_pose_name[who] = "idle"
            elif act.get("pose"):
                pose_name = act["pose"]
                apply_preset(rig, pose_name, frame=f_start)
                apply_preset(rig, pose_name, frame=f_start + dur_frames)
                last_pose_frame[who] = f_start + dur_frames
                last_pose_name[who] = pose_name

        for idx_c, (cname, rig) in enumerate(rigs.items()):
            cursor = last_pose_frame[cname] + round(0.8 * fps)
            phase_idx = 0
            while cursor < total_frames:
                idle_d = get_idle_pose((phase_idx % 4) / 4.0)
                idle_d["turn_z"] = char_turn[cname]
                keyframe_pose(rig, cursor, **idle_d)
                cursor += round(0.9 * fps)
                phase_idx += 1

            # Procedural lip sync & periodic auto-blinks
            if char_talk[cname]:
                for w in words_list:
                    w_start = max(1, to_frame(float(w.get("start", 0.0)), fps))
                    w_end = max(w_start + 2, to_frame(float(w.get("end", 0.0)), fps))
                    mid_f = (w_start + w_end) // 2
                    keyframe_face(rig, "open", "A", frame=w_start)
                    keyframe_face(rig, "open", "O", frame=mid_f)
                    keyframe_face(rig, "open", "closed", frame=w_end)

            blink_t = 0.8 + idx_c * 0.9
            dur_s = total_frames / float(fps)
            while blink_t < dur_s - 0.2:
                bf = to_frame(blink_t, fps)
                keyframe_face(rig, "blink", "smile" if not char_talk[cname] else "closed", frame=bf)
                keyframe_face(rig, "open", "smile" if not char_talk[cname] else "closed", frame=bf + 3)
                blink_t += 3.4

    # 4. Optional UI cards attached in upper-third of camera HUD space
    _build_ui_cards(cards, cam_rig["camera"], fps, total_frames, bmesh, bpy, Euler, Vector, make_toon_material, _iter_fcurves)

    # 6. Render PNG frame sequence
    frames_dir = Path(args.frames_dir).resolve()
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(frames_dir / "frame_")
    bpy.ops.render.render(animation=True)


def _build_ui_cards(cards, cam_obj, fps, total_frames, bmesh, bpy, Euler, Vector, make_toon_material, iter_fcurves) -> None:
    """Create animated HUD title cards and number badges parented to the camera."""
    if not cards:
        return

    col = bpy.context.scene.collection
    bg_dark = make_toon_material("CardDarkBg", "#171B24", flat_unlit=True)
    bg_gold = make_toon_material("CardGoldBg", "#F2C14E", flat_unlit=True)
    txt_white = make_toon_material("CardTextWhite", "#FFFFFF", flat_unlit=True)
    txt_dark = make_toon_material("CardTextDark", "#171B24", flat_unlit=True)

    for idx, card in enumerate(cards):
        f_start = card["_frame"]
        if f_start > total_frames:
            continue
        dur_frames = max(12, round(float(card.get("duration", 2.0)) * fps))
        f_end = min(total_frames, f_start + dur_frames)
        ctype = str(card.get("type", "badge")).lower()
        text = str(card.get("text", ""))

        z_hud = -1.50 * (float(cam_obj.data.lens) / 34.0)
        root = bpy.data.objects.new(f"UICard_{idx}", None)
        root.parent = cam_obj
        root.rotation_mode = "XYZ"
        if ctype == "title":
            root.location = (0.0, 0.45, z_hud)
            box_w, box_h = max(0.46, len(text) * 0.036 + 0.12), 0.12
            bg_mat, fg_mat, txt_size = bg_dark, txt_white, 0.056
        else:
            has_title_overlap = any(
                str(other.get("type", "")).lower() == "title"
                and other["_frame"] <= f_end
                and (other["_frame"] + max(12, round(float(other.get("duration", 2.0)) * fps))) >= f_start
                for other in cards
            )
            y_badge = 0.32 if has_title_overlap else 0.44
            root.location = (0.0, y_badge, z_hud)
            box_w, box_h = max(0.24, len(text) * 0.044 + 0.10), 0.105
            bg_mat, fg_mat, txt_size = bg_gold, txt_dark, 0.058
        col.objects.link(root)

        # Card backing plate
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, verts=bm.verts, vec=(box_w, box_h, 0.008))
        mesh = bpy.data.meshes.new(f"UICardBg_{idx}")
        bm.to_mesh(mesh)
        bm.free()
        plate = bpy.data.objects.new(f"UICardBg_{idx}", mesh)
        plate.parent = root
        plate.visible_shadow = False
        mesh.materials.append(bg_mat)
        col.objects.link(plate)

        # Accent bar on title card
        if ctype == "title":
            bm_bar = bmesh.new()
            bmesh.ops.create_cube(bm_bar, size=1.0)
            bmesh.ops.scale(bm_bar, verts=bm_bar.verts, vec=(box_w, 0.014, 0.009))
            m_bar = bpy.data.meshes.new(f"UICardAccent_{idx}")
            bm_bar.to_mesh(m_bar)
            bm_bar.free()
            bar = bpy.data.objects.new(f"UICardAccent_{idx}", m_bar)
            bar.parent = root
            bar.location = (0.0, -box_h * 0.5 + 0.007, 0.002)
            bar.visible_shadow = False
            m_bar.materials.append(bg_gold)
            col.objects.link(bar)
            card_parts = [plate, bar]
        else:
            card_parts = [plate]

        # Crisp card text
        t_curve = bpy.data.curves.new(name=f"UICardTxt_{idx}", type="FONT")
        t_curve.body = text
        t_curve.size = txt_size
        t_curve.align_x = "CENTER"
        t_curve.align_y = "CENTER"
        t_curve.extrude = 0.002
        t_obj = bpy.data.objects.new(f"UICardTxt_{idx}", t_curve)
        t_obj.parent = root
        t_obj.location = (0.0, 0.003 if ctype == "title" else 0.0, 0.008)
        t_obj.visible_shadow = False
        t_curve.materials.append(fg_mat)
        col.objects.link(t_obj)
        card_parts.append(t_obj)

        # Pop-in / hold / pop-out visibility & scale keyframes
        def _set_vis(hidden: bool, frame: int) -> None:
            for obj in card_parts:
                obj.hide_viewport = hidden
                obj.hide_render = hidden
                obj.keyframe_insert(data_path="hide_viewport", frame=frame)
                obj.keyframe_insert(data_path="hide_render", frame=frame)
                for fc in iter_fcurves(obj):
                    if fc.data_path in ("hide_viewport", "hide_render"):
                        for kp in fc.keyframe_points:
                            kp.interpolation = "CONSTANT"

        if f_start > 1:
            _set_vis(True, 1)
            _set_vis(True, max(1, f_start - 1))
            root.scale = (0.01, 0.01, 0.01)
            root.keyframe_insert(data_path="scale", frame=max(1, f_start - 1))

        _set_vis(False, f_start)
        root.scale = (0.55, 0.55, 0.55)
        root.keyframe_insert(data_path="scale", frame=f_start)

        f_pop = min(f_end, f_start + 4)
        root.scale = (1.06, 1.06, 1.06)
        root.keyframe_insert(data_path="scale", frame=f_pop)

        f_settle = min(f_end, f_start + 7)
        root.scale = (1.0, 1.0, 1.0)
        root.keyframe_insert(data_path="scale", frame=f_settle)

        if f_end < total_frames:
            root.scale = (1.0, 1.0, 1.0)
            root.keyframe_insert(data_path="scale", frame=max(f_settle, f_end - 3))
            root.scale = (0.01, 0.01, 0.01)
            root.keyframe_insert(data_path="scale", frame=f_end)
            _set_vis(False, max(f_start, f_end - 1))
            _set_vis(True, f_end + 1)


def compile_and_render(
    spec_path: str | Path,
    words_path: str | Path = "build/words.json",
    config_path: str | Path = "config.json",
    out_mp4: str | Path = "build/silent.mp4",
    frames_dir: str | Path = "build/frames",
    preview: bool = False,
    max_seconds: float | None = None,
) -> dict:
    """Resolve triggers, launch headless Blender render, and encode silent MP4."""
    cfg_file = Path(config_path).resolve()
    spec_file = Path(spec_path).resolve()
    words_file = Path(words_path).resolve()
    mp4_file = Path(out_mp4).resolve()
    f_dir = Path(frames_dir).resolve()

    config = json.loads(cfg_file.read_text(encoding="utf-8"))
    spec = json.loads(spec_file.read_text(encoding="utf-8"))
    words_data = json.loads(words_file.read_text(encoding="utf-8"))
    fps = int(spec.get("fps", config.get("fps", 30)))

    actions, cards = resolve_timeline_events(spec, words_data, fps)
    print(f"Compiled {len(actions)} actions and {len(cards)} UI cards (fps={fps}).")
    print_action_table(actions)

    blender_cmd = [
        config["blender_path"],
        "--factory-startup",
        "-b",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        "--inside-blender",
        "--config",
        str(cfg_file),
        "--spec",
        str(spec_file),
        "--words",
        str(words_file),
        "--frames-dir",
        str(f_dir),
    ]
    if preview:
        blender_cmd.append("--preview")
    if max_seconds is not None and max_seconds > 0:
        blender_cmd.extend(["--max-seconds", str(max_seconds)])

    t0 = time.perf_counter()
    proc = subprocess.run(blender_cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender scene render failed with exit code {proc.returncode}")
    render_elapsed = time.perf_counter() - t0

    pngs = sorted(f_dir.glob("frame_*.png"))
    if not pngs:
        raise RuntimeError(f"No PNG frames rendered into {f_dir}")

    mp4_file.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_path = config.get("ffmpeg_path", "ffmpeg")
    ffmpeg_cmd = [
        ffmpeg_path,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(f_dir / "frame_%04d.png"),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast" if preview else "medium",
        "-crf",
        "20" if preview else "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_file),
    ]
    subprocess.run(ffmpeg_cmd, check=True)
    return {
        "actions": actions,
        "cards": cards,
        "frame_count": len(pngs),
        "render_seconds": round(render_elapsed, 2),
        "silent_mp4": str(mp4_file),
    }


def main() -> int:
    argv = sys.argv
    if "--inside-blender" in argv:
        sub_argv = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
        parser = argparse.ArgumentParser()
        parser.add_argument("--inside-blender", action="store_true")
        parser.add_argument("--config", required=True)
        parser.add_argument("--spec", required=True)
        parser.add_argument("--words", required=True)
        parser.add_argument("--frames-dir", required=True)
        parser.add_argument("--preview", action="store_true")
        parser.add_argument("--max-seconds", type=float, default=0.0)
        args = parser.parse_args(sub_argv)
        _compile_and_render_inside_blender(args)
        return 0

    parser = argparse.ArgumentParser(description="Compile spec + words.json and render silent MP4.")
    parser.add_argument("spec", help="Path to spec JSON file.")
    parser.add_argument("--words", default="build/words.json")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--out", default="build/silent.mp4")
    parser.add_argument("--frames-dir", default="build/frames")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Render at preview resolution and samples.")
    mode.add_argument("--full", action="store_true", help="Render at full resolution and samples.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Limit render duration (e.g. 10).")
    args = parser.parse_args()

    res = compile_and_render(
        args.spec,
        words_path=args.words,
        config_path=args.config,
        out_mp4=args.out,
        frames_dir=args.frames_dir,
        preview=bool(args.preview),
        max_seconds=args.max_seconds,
    )
    print(
        f"Rendered {res['frame_count']} frames in {res['render_seconds']}s -> {res['silent_mp4']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
