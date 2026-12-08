"""2D sprite billboard character system for Blender (bpy) inside the 3D pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import bmesh
import bpy
from mathutils import Vector

from lib.toon import _mix_rgba_node, parse_color, to_frame


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_CHAR_DIR = _PROJECT_ROOT / "assets" / "characters"


def _ensure_collection(name: str, parent_collection: bpy.types.Collection | None = None) -> bpy.types.Collection:
    target_parent = parent_collection or bpy.context.scene.collection
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target_parent.children.link(col)
    return col


def _iter_fcurves(id_obj) -> Iterable:
    """Yield F-Curves across Blender 4.x and 5.x layered Actions."""
    anim = getattr(id_obj, "animation_data", None)
    if anim is None or anim.action is None:
        return
    act = anim.action
    if hasattr(act, "fcurves"):
        yield from act.fcurves
        return
    slot = getattr(anim, "action_slot", None)
    for layer in getattr(act, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            if slot is not None and hasattr(strip, "channelbag"):
                cb = strip.channelbag(slot)
                if cb is not None:
                    yield from cb.fcurves
            elif hasattr(strip, "channelbags"):
                for cb in strip.channelbags:
                    yield from cb.fcurves


def load_sprite_manifest(sprite_source: str | Path) -> tuple[Path, dict]:
    """Load sprite manifest.json from a character name or sprite directory path."""
    p = Path(sprite_source)
    if (p / "manifest.json").exists():
        root = p.resolve()
    elif (ASSETS_CHAR_DIR / str(sprite_source) / "sprites" / "manifest.json").exists():
        root = (ASSETS_CHAR_DIR / str(sprite_source) / "sprites").resolve()
    elif (ASSETS_CHAR_DIR / str(sprite_source) / "manifest.json").exists():
        root = (ASSETS_CHAR_DIR / str(sprite_source)).resolve()
    else:
        raise FileNotFoundError(f"Sprite manifest.json not found for {sprite_source!r}")

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return root, manifest


def _load_image_cached(path: Path) -> bpy.types.Image:
    resolved = str(path.resolve())
    for img in bpy.data.images:
        try:
            if Path(bpy.path.abspath(img.filepath)).resolve() == Path(resolved):
                return img
        except Exception:
            pass
    img = bpy.data.images.load(resolved, check_existing=True)
    img.alpha_mode = "STRAIGHT"
    return img


def _make_contact_shadow_material(name: str) -> bpy.types.Material:
    """Soft grounded radial contact shadow blob directly under the sprite feet."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = parse_color("#1D1626")
    em.inputs["Strength"].default_value = 1.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "QUADRATIC_SPHERE"
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Location"].default_value = (-1.0, -1.0, 0.0)
    mapping.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
    nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], grad.inputs["Vector"])

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(grad.outputs["Fac"], mul.inputs[0])
    mul.inputs[1].default_value = 0.34

    nt.links.new(mul.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(em.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def _build_sprite_swap_material(
    name: str,
    sprite_entries: list[tuple[int, str, Path]],
    flip_x: bool = False,
    warm_grade: tuple[float, float, float] = (1.03, 0.99, 0.94),
) -> bpy.types.Material:
    """Create a single-plane BLENDED alpha shader that swaps sprite textures via plane['sprite_idx']."""
    mat = bpy.data.materials.new(name=f"{name}_billboard_mat")
    if mat.node_tree is None:
        mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"

    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (680, 0)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.location = (440, 120)
    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (440, -40)
    em.inputs["Strength"].default_value = 1.0

    # UV coordinates (optionally mirrored horizontally so 3/4 sprites face left or right)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-900, 0)
    uv_sock = tc.outputs["UV"]
    if flip_x:
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-700, 0)
        mp.inputs["Location"].default_value = (1.0, 0.0, 0.0)
        mp.inputs["Scale"].default_value = (-1.0, 1.0, 1.0)
        nt.links.new(uv_sock, mp.inputs["Vector"])
        uv_sock = mp.outputs["Vector"]

    # Object attribute reading plane["sprite_idx"] per frame cleanly during animation render
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.location = (-700, 260)
    attr.attribute_type = "OBJECT"
    attr.attribute_name = "sprite_idx"

    cur_col = None
    cur_alpha = None

    for order, (idx, key_label, png_path) in enumerate(sprite_entries):
        y_off = -order * 240
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (-460, y_off)
        tex.name = f"Sprite_{key_label}"
        tex.image = _load_image_cached(png_path)
        tex.extension = "CLIP"
        nt.links.new(uv_sock, tex.inputs["Vector"])

        if cur_col is None:
            cur_col = tex.outputs["Color"]
            cur_alpha = tex.outputs["Alpha"]
            continue

        cmp_n = nt.nodes.new("ShaderNodeMath")
        cmp_n.operation = "COMPARE"
        cmp_n.location = (-200, y_off + 90)
        nt.links.new(attr.outputs["Fac"], cmp_n.inputs[0])
        cmp_n.inputs[1].default_value = float(idx)
        cmp_n.inputs[2].default_value = 0.25

        _, fac_c, col_a, col_b, out_c = _mix_rgba_node(
            nt, blend_type="MIX", clamp_result=True, location=(20, y_off + 60)
        )
        nt.links.new(cmp_n.outputs["Value"], fac_c)
        nt.links.new(cur_col, col_a)
        nt.links.new(tex.outputs["Color"], col_b)
        cur_col = out_c

        mix_a = nt.nodes.new("ShaderNodeMix")
        mix_a.data_type = "FLOAT"
        mix_a.clamp_factor = True
        mix_a.location = (20, y_off - 90)
        nt.links.new(cmp_n.outputs["Value"], mix_a.inputs[0])
        nt.links.new(cur_alpha, mix_a.inputs[2])
        nt.links.new(tex.outputs["Alpha"], mix_a.inputs[3])
        cur_alpha = mix_a.outputs[0]

    # Subtle golden-hour color integration so 2D sprites harmonize with warm 3D lighting
    _, g_fac, g_a, g_b, g_out = _mix_rgba_node(
        nt, blend_type="MULTIPLY", clamp_result=True, location=(250, -40)
    )
    g_fac.default_value = 1.0
    nt.links.new(cur_col, g_a)
    g_b.default_value = (warm_grade[0], warm_grade[1], warm_grade[2], 1.0)

    nt.links.new(g_out, em.inputs["Color"])
    nt.links.new(cur_alpha, mix_sh.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(em.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_billboard_character(
    name: str,
    sprite_source: str | Path,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    camera_obj: bpy.types.Object | None = None,
    height_scale: float = 1.0,
    angle: str = "front",
    flip_x: bool = False,
    states_filter: Iterable[str] | None = None,
    collection: bpy.types.Collection | None = None,
) -> dict:
    """Create a Z-locked camera-facing 2D sprite billboard character anchored at Z=0.0."""
    sprites_root, manifest = load_sprite_manifest(sprite_source)
    col = _ensure_collection(name, parent_collection=collection)

    ortho_scale = float(manifest.get("ortho_scale", 2.05))
    cam_center_z = float(manifest.get("cam_center_z", 0.88))
    bottom_z = (cam_center_z - ortho_scale * 0.5) * float(height_scale)
    top_z = (cam_center_z + ortho_scale * 0.5) * float(height_scale)
    half_w = 0.5 * ortho_scale * float(height_scale)

    # 1. Root Empty placed at ground anchor Z = 0.0 (walk/move_to animates this root)
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.16
    root.rotation_mode = "XYZ"
    root.location = tuple(position)
    col.objects.link(root)

    # 2. Collect sprite entries for requested angle(s)
    requested_states = set(states_filter) if states_filter is not None else None
    sprite_entries: list[tuple[int, str, Path]] = []
    state_to_idx: dict[str, int] = {}

    # Always support referencing by 'state' (within chosen angle) or 'angle/state'
    for item in manifest.get("sprites", []):
        ang = item["angle"]
        st = item["state"]
        if ang != angle and not (requested_states and f"{ang}/{st}" in requested_states):
            continue
        if requested_states is not None and st not in requested_states and f"{ang}/{st}" not in requested_states:
            continue
        png_path = sprites_root / item["file"]
        if not png_path.exists():
            continue
        idx = len(sprite_entries)
        key = st if ang == angle else f"{ang}/{st}"
        sprite_entries.append((idx, key, png_path))
        state_to_idx[key] = idx
        state_to_idx[f"{ang}/{st}"] = idx

    if not sprite_entries:
        raise RuntimeError(f"No sprite PNGs resolved for {name!r} (angle={angle!r})")

    # 3. Flat vertical quad plane facing -Y with soles strictly at Z = 0.0
    bm = bmesh.new()
    v_bl = bm.verts.new((-half_w, 0.0, bottom_z))
    v_br = bm.verts.new((half_w, 0.0, bottom_z))
    v_tr = bm.verts.new((half_w, 0.0, top_z))
    v_tl = bm.verts.new((-half_w, 0.0, top_z))
    face = bm.faces.new((v_bl, v_br, v_tr, v_tl))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(f"{name}_BillboardMesh")
    bm.to_mesh(mesh)
    bm.free()

    plane = bpy.data.objects.new(f"{name}_Billboard", mesh)
    plane.parent = root
    plane.rotation_mode = "XYZ"
    plane.visible_shadow = True
    plane["sprite_idx"] = state_to_idx.get("smiling", state_to_idx.get("neutral", 0))
    mat = _build_sprite_swap_material(name, sprite_entries, flip_x=flip_x)
    mesh.materials.append(mat)
    col.objects.link(plane)

    # Z-locked billboard constraint so plane rotates only horizontally around Z to face camera
    if camera_obj is not None:
        con = plane.constraints.new(type="LOCKED_TRACK")
        con.target = camera_obj
        con.track_axis = "TRACK_NEGATIVE_Y"
        con.lock_axis = "LOCK_Z"

    # 4. Soft ground contact shadow disc right under the soles (prevents floating cutout look)
    bm_sh = bmesh.new()
    bmesh.ops.create_grid(bm_sh, x_segments=1, y_segments=1, size=0.34 * float(height_scale))
    sh_mesh = bpy.data.meshes.new(f"{name}_ContactShadowMesh")
    bm_sh.to_mesh(sh_mesh)
    bm_sh.free()
    # Add planar UV for radial gradient
    sh_uv = sh_mesh.uv_layers.new(name="UVMap")
    for poly in sh_mesh.polygons:
        for li in poly.loop_indices:
            co = sh_mesh.vertices[sh_mesh.loops[li].vertex_index].co
            sh_uv.data[li].uv = (
                (co.x / (0.68 * float(height_scale))) + 0.5,
                (co.y / (0.68 * float(height_scale))) + 0.5,
            )
    sh_obj = bpy.data.objects.new(f"{name}_ContactShadow", sh_mesh)
    sh_obj.parent = root
    sh_obj.location = (0.0, 0.0, 0.002)
    sh_obj.scale = (1.15, 0.72, 1.0)
    sh_obj.visible_shadow = False
    sh_mesh.materials.append(_make_contact_shadow_material(f"{name}_ContactShadowMat"))
    col.objects.link(sh_obj)

    return {
        "name": name,
        "collection": col,
        "root": root,
        "plane": plane,
        "contact_shadow": sh_obj,
        "manifest": manifest,
        "state_to_idx": state_to_idx,
        "angle": angle,
        "base_position": tuple(position),
    }


def _pick_mouth_sprite(word_clean: str) -> str:
    """Choose an expressive talking sprite variant from word phonetics."""
    if not word_clean:
        return "talking"
    if any(ch in word_clean for ch in ("o", "u")) and len(word_clean) <= 5:
        return "talking_O"
    if any(ch in word_clean for ch in ("e", "i")):
        return "talking_E"
    if word_clean[0] in ("m", "b", "p"):
        return "talking_MB"
    return "talking"


def _resolve_sprite_key(state_to_idx: dict[str, int], candidate: str, fallback: str = "neutral") -> str:
    if candidate in state_to_idx:
        return candidate
    if fallback in state_to_idx:
        return fallback
    return next(iter(state_to_idx))


def build_billboard_timeline(
    bb_rig: dict,
    actions: list[dict],
    words: list[dict],
    total_frames: int,
    fps: int = 30,
    talk: bool = True,
    blink_interval_sec: float = 3.2,
    blink_offset_sec: float = 0.45,
    get_anchor_fn=None,
) -> None:
    """Compile per-frame sprite texture swaps, walk cycles, gestures, blinks, and pop-squash."""
    plane = bb_rig["plane"]
    root = bb_rig["root"]
    st_map = bb_rig["state_to_idx"]

    frame_state = [_resolve_sprite_key(st_map, "smiling", "neutral")] * (total_frames + 1)
    frame_locked = [False] * (total_frames + 1)
    gesture_pop_frames: set[int] = set()

    # 1. Idle breathing cycle across baseline frames (subtle 4-frame loop at ~3 Hz)
    idle_step_frames = max(6, round(0.32 * fps))
    for f in range(1, total_frames + 1):
        idle_idx = ((f - 1) // idle_step_frames) % 4
        cand = f"idle_{idle_idx:02d}"
        if cand in st_map:
            frame_state[f] = cand

    # 2. Apply actions (move_to walk cycles, gesture holds, and expression changes)
    cur_face_base = "smiling"
    for act in sorted(actions, key=lambda a: a["_frame"]):
        f_start = act["_frame"]
        if f_start > total_frames:
            continue
        dur_frames = max(6, round(float(act.get("duration", 1.0)) * fps))
        f_end = min(total_frames, f_start + dur_frames)

        # Face override mapping onto sprite names
        if act.get("face"):
            eyes, mouth = act["face"][0], act["face"][1]
            if eyes in ("happy", "happy-arc"):
                cur_face_base = "happy"
            elif eyes in ("surprised", "wide"):
                cur_face_base = "surprised"
            elif eyes in ("angry", "sad"):
                cur_face_base = "angry"
            elif mouth == "smile":
                cur_face_base = "smiling"
            elif mouth in ("open", "A"):
                cur_face_base = "talking"
            elif mouth in ("o", "O"):
                cur_face_base = "talking_O"
            else:
                cur_face_base = "neutral"

            for f in range(f_start, min(total_frames + 1, f_start + round(0.8 * fps))):
                frame_state[f] = _resolve_sprite_key(st_map, cur_face_base)

        if act.get("move_to") and get_anchor_fn is not None:
            target_loc = get_anchor_fn(act["move_to"]).location.copy()
            cur_loc = root.location.copy()
            root.location = cur_loc
            root.keyframe_insert(data_path="location", frame=f_start)
            root.location = target_loc
            root.keyframe_insert(data_path="location", frame=f_end)

            walk_step = max(3, round(0.11 * fps))
            for f in range(f_start, f_end + 1):
                w_idx = ((f - f_start) // walk_step) % 6
                wk = f"walk_{w_idx:02d}"
                if wk in st_map:
                    frame_state[f] = wk
                    frame_locked[f] = True
            gesture_pop_frames.add(f_start)
        elif act.get("pose") and act["pose"] != "idle":
            pose_name = act["pose"]
            if pose_name in st_map:
                for f in range(f_start, f_end + 1):
                    frame_state[f] = pose_name
                    frame_locked[f] = True
                gesture_pop_frames.add(f_start)

    # 3. TTS / faster-whisper word-driven mouth sync (for talking character when not gesturing)
    if talk and words:
        for w in words:
            ws = float(w.get("start", 0.0))
            we = float(w.get("end", ws))
            if we - ws < 0.08:
                continue
            f0 = to_frame(ws, fps)
            f1 = min(total_frames, max(f0 + 2, to_frame(we, fps)))
            if f0 > total_frames:
                continue
            w_clean = str(w.get("clean", ""))
            vowel_sp = _resolve_sprite_key(st_map, _pick_mouth_sprite(w_clean), "talking")
            open_end = max(f0 + 1, f0 + round((f1 - f0) * 0.72))

            # Optional brief M/B press on bilabial word onset
            if w_clean.startswith(("m", "b", "p")) and "talking_MB" in st_map and (f1 - f0) >= 4:
                if not frame_locked[f0]:
                    frame_state[f0] = "talking_MB"
                open_start = f0 + 1
            else:
                open_start = f0

            for f in range(open_start, min(open_end + 1, total_frames + 1)):
                if not frame_locked[f]:
                    frame_state[f] = vowel_sp
            for f in range(open_end + 1, min(f1 + 1, total_frames + 1)):
                if not frame_locked[f]:
                    frame_state[f] = _resolve_sprite_key(st_map, "smiling", "neutral")

    # 4. Natural periodic 3-frame eye blinks
    if "blink" in st_map:
        t_blink = max(0.9, blink_offset_sec + blink_interval_sec)
        while True:
            bf = round(t_blink * fps)
            if bf + 2 >= total_frames:
                break
            if not frame_locked[bf] and frame_state[bf] not in ("happy", "surprised", "angry"):
                for k in range(bf, min(total_frames + 1, bf + 3)):
                    frame_state[k] = "blink"
            t_blink += blink_interval_sec

    # 5. Emit CONSTANT sprite_idx keyframes only when sprite state changes
    prev_idx = None
    for f in range(1, total_frames + 1):
        idx = st_map[frame_state[f]]
        if idx != prev_idx:
            plane["sprite_idx"] = idx
            plane.keyframe_insert(data_path='["sprite_idx"]', frame=f)
            prev_idx = idx

    for fc in _iter_fcurves(plane):
        if fc.data_path == '["sprite_idx"]':
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"

    # 6. Subtle 2D squash-and-stretch pop on gesture/walk starts so swaps feel lively
    plane.scale = (1.0, 1.0, 1.0)
    plane.keyframe_insert(data_path="scale", frame=1)
    for pf in sorted(gesture_pop_frames):
        if pf <= 1 or pf + 5 > total_frames:
            continue
        plane.scale = (1.0, 1.0, 1.0)
        plane.keyframe_insert(data_path="scale", frame=pf - 1)
        plane.scale = (1.045, 1.0, 0.955)
        plane.keyframe_insert(data_path="scale", frame=pf + 1)
        plane.scale = (0.975, 1.0, 1.03)
        plane.keyframe_insert(data_path="scale", frame=pf + 3)
        plane.scale = (1.0, 1.0, 1.0)
        plane.keyframe_insert(data_path="scale", frame=pf + 5)
