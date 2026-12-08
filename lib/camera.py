"""Camera rig and movement animation helpers for Blender (bpy)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterable

import bpy
from mathutils import Vector

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from lib.toon import to_frame
from lib.world import get_anchor


def _resolve_point(
    ref: str | Iterable[float] | None,
    default: Vector,
    spot_z_offset: float = 0.0,
) -> Vector:
    if ref is None:
        return default.copy()
    if isinstance(ref, str):
        anchor = get_anchor(ref)
        loc = anchor.location.copy()
        if spot_z_offset and anchor.get("anchor_type") == "spot":
            loc.z += spot_z_offset
        return loc
    vals = [float(v) for v in ref]
    if len(vals) != 3:
        raise ValueError(f"Expected 3D point or anchor name, got {ref!r}")
    return Vector(vals)


def create_camera_rig(
    name: str = "MainCamera",
    lens: float = 34.0,
    start_pos: str | Iterable[float] = "camera_start",
    start_target: str | Iterable[float] = "camera_focus",
) -> dict[str, bpy.types.Object]:
    """Create a Blender Camera tracked smoothly to a look-at target Empty."""
    scene = bpy.context.scene
    col = scene.collection

    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = float(lens)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 250.0

    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = _resolve_point(start_pos, Vector((0.0, -4.85, 1.45)))
    col.objects.link(cam_obj)

    target_obj = bpy.data.objects.new(f"{name}_Target", None)
    target_obj.empty_display_type = "PLAIN_AXES"
    target_obj.empty_display_size = 0.25
    target_obj.location = _resolve_point(
        start_target, Vector((0.0, 0.45, 1.05)), spot_z_offset=1.05
    )
    col.objects.link(target_obj)

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target_obj
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    scene.camera = cam_obj
    return {"camera": cam_obj, "target": target_obj}


def _ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def apply_camera_moves(
    cam_rig: dict[str, bpy.types.Object],
    moves: list[dict],
    fps: int = 30,
) -> None:
    """Keyframe camera and look-at target movements from spec camera entries.

    Supported move types:
      - 'push_in' / 'between_anchors' / 'dolly': move camera from -> to anchor
      - 'pan': keep camera steady (or move) while panning target from -> to
      - 'orbit': circular arc around center anchor from angle_start to angle_end (deg)
    """
    cam_obj = cam_rig["camera"]
    target_obj = cam_rig["target"]

    cur_cam = cam_obj.location.copy()
    cur_target = target_obj.location.copy()

    # Ensure initial frame 1 keyframe exists
    cam_obj.keyframe_insert(data_path="location", frame=1)
    target_obj.keyframe_insert(data_path="location", frame=1)

    for mv in sorted(moves, key=lambda m: float(m.get("start", 0.0))):
        move_type = str(mv.get("move", "push_in")).lower()
        t_start = float(mv.get("start", 0.0))
        t_end = float(mv.get("end", t_start + 3.0))
        f_start = to_frame(t_start, fps)
        f_end = max(f_start + 1, to_frame(t_end, fps))

        if move_type in ("push_in", "dolly", "between_anchors", "move"):
            p_from = _resolve_point(mv.get("from"), cur_cam)
            p_to = _resolve_point(mv.get("to"), p_from)
            tgt_from = _resolve_point(
                mv.get("target_from", mv.get("target")), cur_target, spot_z_offset=1.05
            )
            tgt_to = _resolve_point(
                mv.get("target_to", mv.get("target")), tgt_from, spot_z_offset=1.05
            )

            cam_obj.location = p_from
            target_obj.location = tgt_from
            cam_obj.keyframe_insert(data_path="location", frame=f_start)
            target_obj.keyframe_insert(data_path="location", frame=f_start)

            cam_obj.location = p_to
            target_obj.location = tgt_to
            cam_obj.keyframe_insert(data_path="location", frame=f_end)
            target_obj.keyframe_insert(data_path="location", frame=f_end)

            cur_cam = p_to.copy()
            cur_target = tgt_to.copy()

        elif move_type == "pan":
            cam_pos = _resolve_point(mv.get("from"), cur_cam)
            tgt_from = _resolve_point(
                mv.get("target_from", mv.get("from_target")), cur_target, spot_z_offset=1.05
            )
            tgt_to = _resolve_point(
                mv.get("target_to", mv.get("to")), tgt_from, spot_z_offset=1.05
            )

            cam_obj.location = cam_pos
            target_obj.location = tgt_from
            cam_obj.keyframe_insert(data_path="location", frame=f_start)
            target_obj.keyframe_insert(data_path="location", frame=f_start)

            cam_obj.location = cam_pos
            target_obj.location = tgt_to
            cam_obj.keyframe_insert(data_path="location", frame=f_end)
            target_obj.keyframe_insert(data_path="location", frame=f_end)

            cur_cam = cam_pos.copy()
            cur_target = tgt_to.copy()

        elif move_type == "orbit":
            center = _resolve_point(
                mv.get("around", mv.get("target")), cur_target, spot_z_offset=1.05
            )
            start_pos = _resolve_point(mv.get("from"), cur_cam)
            offset_xy = Vector((start_pos.x - center.x, start_pos.y - center.y, 0.0))
            radius = float(mv.get("radius", max(2.2, offset_xy.length)))
            base_angle = math.atan2(offset_xy.y, offset_xy.x) if offset_xy.length > 1e-4 else -math.pi * 0.5
            z_start = float(mv.get("height_start", start_pos.z))
            z_end = float(mv.get("height_end", start_pos.z))

            ang0 = math.radians(float(mv.get("angle_start", 0.0)))
            ang1 = math.radians(float(mv.get("angle_end", 28.0)))

            span = max(1, f_end - f_start)
            step = max(1, min(6, span // 8 or 1))
            frames = list(range(f_start, f_end, step))
            if frames[-1] != f_end:
                frames.append(f_end)

            for f in frames:
                u = (f - f_start) / span
                s = _ease_in_out(u)
                ang = base_angle + ang0 + (ang1 - ang0) * s
                z = z_start + (z_end - z_start) * s
                pos = Vector((center.x + radius * math.cos(ang), center.y + radius * math.sin(ang), z))
                cam_obj.location = pos
                target_obj.location = center
                cam_obj.keyframe_insert(data_path="location", frame=f)
                target_obj.keyframe_insert(data_path="location", frame=f)

            cur_cam = cam_obj.location.copy()
            cur_target = center.copy()

        else:
            raise ValueError(f"Unsupported camera move type: {move_type!r}")
