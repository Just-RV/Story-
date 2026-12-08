"""Stylized chunky 3D character rig with Armature bones, JSON config, and driver-driven face layer."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    import bmesh
    import bpy
    from mathutils import Euler, Matrix, Vector
    from mathutils.bvhtree import BVHTree
    from lib.toon import (
    add_inverted_hull_outline,
    get_outline_material,
    make_toon_material,
    make_toon_plaid_material,
    parse_color,
)
except ImportError:
    bmesh = None
    bpy = None
    Euler = Matrix = Vector = BVHTree = None

if TYPE_CHECKING:
    import bmesh
    import bpy


EYE_STATES = ("open", "blink", "happy-arc", "angry", "wide")
MOUTH_STATES = ("closed", "A", "E", "O", "M/B", "smile")

EYE_STATE_INDEX = {name: idx for idx, name in enumerate(EYE_STATES)}
MOUTH_STATE_INDEX = {name: idx for idx, name in enumerate(MOUTH_STATES)}

# Map legacy stickman names cleanly so existing specs keep working seamlessly
EYE_ALIASES = {
    "open": "open",
    "closed": "blink",
    "blink": "blink",
    "happy": "happy-arc",
    "happy-arc": "happy-arc",
    "angry": "angry",
    "sad": "angry",
    "surprised": "wide",
    "wide": "wide",
}
MOUTH_ALIASES = {
    "closed": "closed",
    "flat": "closed",
    "a": "A",
    "A": "A",
    "open": "A",
    "e": "E",
    "E": "E",
    "o": "O",
    "O": "O",
    "m": "M/B",
    "b": "M/B",
    "mb": "M/B",
    "M/B": "M/B",
    "smile": "smile",
    "sad": "closed",
}

CHARACTERS_DIR = Path(_PROJECT_ROOT) / "characters"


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


def load_character_config(config_or_path: str | Path | dict | None = None, overrides: dict | None = None) -> dict:
    """Load character appearance/outfit/accessory config from JSON with optional overrides."""
    base: dict = {
        "name": "character",
        "skin_color": "#F6C29D",
        "blush_color": "#EE8278",
        "outfit": {
            "style": "jacket",
            "shirt_color": "#F5E9D3",
            "jacket_color": "#DF8330",
            "pants_color": "#374B68",
            "shoes_color": "#4C3122",
            "sole_color": "#261A15",
            "belt_color": "#3B261B",
            "buckle_color": "#F5C44E",
            "gloves_color": "#F6C29D",
        },
        "hair": {
            "style": "tuft",
            "color": "#4B3022",
        },
        "hat": False,
        "scarf": False,
        "headband": False,
        "proportions": {
            "height": 1.50,
            "head_ratio": 0.40,
            "chub": 1.0,
        },
        "outline_thickness": 0.0085,
    }

    loaded: dict = {}
    if isinstance(config_or_path, dict):
        loaded = dict(config_or_path)
    elif config_or_path is not None:
        p = Path(config_or_path)
        if not p.exists():
            candidate = CHARACTERS_DIR / f"{config_or_path}.json"
            if candidate.exists():
                p = candidate
            else:
                raise FileNotFoundError(f"Character config JSON not found: {config_or_path!r}")
        loaded = json.loads(p.read_text(encoding="utf-8"))

    for src in (loaded, overrides or {}):
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k] = {**base[k], **v}
            else:
                base[k] = v

    # Legacy single-color fallback from old specs ("color": "#5B8DEF")
    if "color" in base and "color" in (overrides or {}):
        base["outfit"]["jacket_color"] = overrides["color"]
    return base


def _create_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    collection: bpy.types.Collection,
    material: bpy.types.Material,
    smooth: bool = True,
    cast_shadow: bool = True,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    if smooth:
        for face in bm.faces:
            face.smooth = True
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.rotation_mode = "XYZ"
    obj.visible_shadow = cast_shadow
    if material is not None:
        mesh.materials.append(material)
    collection.objects.link(obj)
    return obj


def _bind_to_armature(
    obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    weights: dict[str, list[tuple[int, float]]] | str,
    outline_thickness: float = 0.0085,
    outline_mat: bpy.types.Material | None = None,
    bevel_width: float = 0.0,
    subsurf_levels: int = 0,
) -> bpy.types.Object:
    """Parent mesh to Armature, assign vertex weights, add Armature + Subsurf + Outline modifiers."""
    obj.parent = arm_obj
    if isinstance(weights, str):
        vg = obj.vertex_groups.new(name=weights)
        vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    else:
        for bone_name, pairs in weights.items():
            vg = obj.vertex_groups.new(name=bone_name)
            for vidx, w in pairs:
                if w > 0.0:
                    vg.add([vidx], float(w), "REPLACE")

    arm_mod = obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_deform_preserve_volume = True

    if subsurf_levels > 0:
        sub = obj.modifiers.new("SmoothSubsurf", "SUBSURF")
        sub.levels = int(subsurf_levels)
        sub.render_levels = int(subsurf_levels)

    if outline_thickness > 0.0 or bevel_width > 0.0:
        add_inverted_hull_outline(
            obj,
            thickness=outline_thickness,
            outline_mat=outline_mat,
            bevel_width=bevel_width,
        )
    return obj


def _loft_rings(
    bm: bmesh.types.BMesh,
    rings: list[tuple[Vector, float, float, int]],
    cap_bottom: bool = True,
    cap_top: bool = True,
    axis: str = "Z",
    rot_mats: list[Matrix] | None = None,
) -> list[list[bmesh.types.BMVert]]:
    """Build a smooth lofted tube/capsule from (center, rx, ry, segs) rings."""
    n_segs = rings[0][3]
    vert_rings: list[list[bmesh.types.BMVert]] = []
    for idx, (center, rx, ry, _) in enumerate(rings):
        ring: list[bmesh.types.BMVert] = []
        rmat = rot_mats[idx] if rot_mats is not None else Matrix.Identity(3)
        for s in range(n_segs):
            ang = 2.0 * math.pi * s / n_segs
            local = Vector((rx * math.cos(ang), ry * math.sin(ang), 0.0))
            if axis == "Y":
                local = Vector((rx * math.cos(ang), 0.0, ry * math.sin(ang)))
            pt = center + (rmat @ local)
            ring.append(bm.verts.new(pt))
        vert_rings.append(ring)

    for i in range(len(vert_rings) - 1):
        r0 = vert_rings[i]
        r1 = vert_rings[i + 1]
        for s in range(n_segs):
            sn = (s + 1) % n_segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    if cap_bottom:
        c_bot = bm.verts.new(rings[0][0])
        r0 = vert_rings[0]
        for s in range(n_segs):
            sn = (s + 1) % n_segs
            bm.faces.new((c_bot, r0[sn], r0[s]))
    if cap_top:
        c_top = bm.verts.new(rings[-1][0])
        rt = vert_rings[-1]
        for s in range(n_segs):
            sn = (s + 1) % n_segs
            bm.faces.new((c_top, rt[s], rt[sn]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return vert_rings


def _make_quad_sphere_bmesh(radius_xyz: tuple[float, float, float], cuts: int = 4) -> bmesh.types.BMesh:
    """Create a pole-free quad-sphere sculpted from a subdivided cube."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    rx, ry, rz = radius_xyz
    for v in bm.verts:
        n = v.co.normalized()
        v.co = Vector((n.x * rx, n.y * ry, n.z * rz))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _make_head_mesh(
    name: str,
    head_center_z: float,
    rx: float,
    ry: float,
    rz: float,
    collection: bpy.types.Collection,
    skin_mat: bpy.types.Material,
    arm_obj: bpy.types.Object,
    outline_thickness: float,
    outline_mat: bpy.types.Material,
) -> tuple[bpy.types.Object, "BVHTree"]:
    """Build an oversized rounded stylized head with smooth quad topology and return (obj, bvh)."""
    bm = _make_quad_sphere_bmesh((rx, ry, rz), cuts=5)
    for v in bm.verts:
        nz = v.co.z / max(rz, 1e-4)
        cheek_factor = 1.0 + 0.060 * math.exp(-((nz + 0.22) / 0.36) ** 2)
        v.co.x *= cheek_factor
        if v.co.y < 0.0:
            v.co.y *= 0.96
        v.co.z += head_center_z
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    head_bvh = BVHTree.FromBMesh(bm)

    obj = _create_mesh_object(f"{name}_head", bm, collection, skin_mat, smooth=True)
    _bind_to_armature(
        obj,
        arm_obj,
        "head",
        outline_thickness=outline_thickness,
        outline_mat=outline_mat,
        subsurf_levels=1,
    )
    return obj, head_bvh


def _project_to_head(
    head_bvh: "BVHTree",
    head_center_z: float,
    x: float,
    z_local: float,
    offset: float = 0.004,
) -> Vector:
    """Project 2D face coordinates (x, z_local) strictly outward in front of the head surface."""
    ray_origin = Vector((x, -1.2, head_center_z + z_local))
    ray_dir = Vector((0.0, 1.0, 0.0))
    loc, norm, _, _ = head_bvh.ray_cast(ray_origin, ray_dir)
    if loc is not None and norm is not None:
        out_n = norm.normalized()
        if out_n.y > 0.0:
            out_n = -out_n
        return loc + out_n * offset
    return Vector((x, -0.28 - offset, head_center_z + z_local))


def _build_curved_patch_bmesh(
    head_bvh: "BVHTree",
    head_center_z: float,
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    offset: float,
    n_radial: int = 36,
    n_rings: int = 4,
    angle_deg: float = 0.0,
    top_clip: float | None = None,
    bottom_clip: float | None = None,
    thickness_back: float = 0.0012,
) -> bmesh.types.BMesh:
    """Create a smooth curved 2.5D decal disc/ellipse conforming tightly to the head surface."""
    bm = bmesh.new()
    ca = math.cos(math.radians(angle_deg))
    sa = math.sin(math.radians(angle_deg))

    def _to_xz(u: float, v: float) -> tuple[float, float]:
        lx = u * rx
        lz = v * rz
        if top_clip is not None:
            lz = min(lz, top_clip * rz)
        if bottom_clip is not None:
            lz = max(lz, bottom_clip * rz)
        rx_pt = lx * ca - lz * sa
        rz_pt = lx * sa + lz * ca
        return cx + rx_pt, cz + rz_pt

    front_center = _project_to_head(head_bvh, head_center_z, *_to_xz(0.0, 0.0), offset=offset)
    fc_vert = bm.verts.new(front_center)

    ring_verts: list[list[bmesh.types.BMVert]] = []
    for r_idx in range(1, n_rings + 1):
        rad = r_idx / n_rings
        ring: list[bmesh.types.BMVert] = []
        for s in range(n_radial):
            th = 2.0 * math.pi * s / n_radial
            px, pz = _to_xz(rad * math.cos(th), rad * math.sin(th))
            pt = _project_to_head(head_bvh, head_center_z, px, pz, offset=offset)
            ring.append(bm.verts.new(pt))
        ring_verts.append(ring)

    r_inner = ring_verts[0]
    for s in range(n_radial):
        sn = (s + 1) % n_radial
        bm.faces.new((fc_vert, r_inner[sn], r_inner[s]))

    for r_idx in range(len(ring_verts) - 1):
        r0 = ring_verts[r_idx]
        r1 = ring_verts[r_idx + 1]
        for s in range(n_radial):
            sn = (s + 1) % n_radial
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    if thickness_back > 0.0:
        r_outer = ring_verts[-1]
        back_ring: list[bmesh.types.BMVert] = []
        for s in range(n_radial):
            th = 2.0 * math.pi * s / n_radial
            px, pz = _to_xz(math.cos(th), math.sin(th))
            pt = _project_to_head(head_bvh, head_center_z, px, pz, offset=max(0.0002, offset - thickness_back))
            back_ring.append(bm.verts.new(pt))
        for s in range(n_radial):
            sn = (s + 1) % n_radial
            bm.faces.new((r_outer[s], r_outer[sn], back_ring[sn], back_ring[s]))

    return bm


def _build_curved_ribbon_bmesh(
    head_bvh: "BVHTree",
    head_center_z: float,
    pts_xz: list[tuple[float, float]],
    half_width: float,
    offset: float,
    taper_ends: bool = True,
    thickness_back: float = 0.0014,
) -> bmesh.types.BMesh:
    """Create a smooth curved decal stroke following pts_xz across the head surface."""
    bm = bmesh.new()
    n = len(pts_xz)
    if n < 2:
        return bm

    top_verts: list[bmesh.types.BMVert] = []
    bot_verts: list[bmesh.types.BMVert] = []
    back_top: list[bmesh.types.BMVert] = []
    back_bot: list[bmesh.types.BMVert] = []

    for i, (px, pz) in enumerate(pts_xz):
        if i == 0:
            dx = pts_xz[1][0] - px
            dz = pts_xz[1][1] - pz
        elif i == n - 1:
            dx = px - pts_xz[-2][0]
            dz = pz - pts_xz[-2][1]
        else:
            dx = pts_xz[i + 1][0] - pts_xz[i - 1][0]
            dz = pts_xz[i + 1][1] - pts_xz[i - 1][1]

        length = max(1e-5, math.hypot(dx, dz))
        nx, nz = -dz / length, dx / length

        u = i / (n - 1)
        taper = math.sin(u * math.pi) ** 0.35 if taper_ends else 1.0
        w = max(half_width * 0.25, half_width * taper)

        pt_t = _project_to_head(head_bvh, head_center_z, px + nx * w, pz + nz * w, offset=offset)
        pt_b = _project_to_head(head_bvh, head_center_z, px - nx * w, pz - nz * w, offset=offset)
        top_verts.append(bm.verts.new(pt_t))
        bot_verts.append(bm.verts.new(pt_b))

        bt = _project_to_head(head_bvh, head_center_z, px + nx * w, pz + nz * w, offset=max(0.0002, offset - thickness_back))
        bb = _project_to_head(head_bvh, head_center_z, px - nx * w, pz - nz * w, offset=max(0.0002, offset - thickness_back))
        back_top.append(bm.verts.new(bt))
        back_bot.append(bm.verts.new(bb))

    for i in range(n - 1):
        bm.faces.new((top_verts[i], top_verts[i + 1], bot_verts[i + 1], bot_verts[i]))
        bm.faces.new((back_bot[i], back_bot[i + 1], back_top[i + 1], back_top[i]))
        bm.faces.new((top_verts[i + 1], top_verts[i], back_top[i], back_top[i + 1]))
        bm.faces.new((bot_verts[i], bot_verts[i + 1], back_bot[i + 1], back_bot[i]))

    bm.faces.new((top_verts[0], bot_verts[0], back_bot[0], back_top[0]))
    bm.faces.new((bot_verts[-1], top_verts[-1], back_top[-1], back_bot[-1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _build_curved_ring_bmesh(
    head_bvh: "BVHTree",
    head_center_z: float,
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    stroke_w: float,
    offset: float,
    n_segs: int = 36,
    top_clip: float | None = None,
    bottom_clip: float | None = None,
) -> bmesh.types.BMesh:
    """Create a closed curved lip/lash outline ring projected onto the head."""
    bm = bmesh.new()
    outer_v: list[bmesh.types.BMVert] = []
    inner_v: list[bmesh.types.BMVert] = []

    for s in range(n_segs):
        th = 2.0 * math.pi * s / n_segs
        ux, uz = math.cos(th), math.sin(th)
        ix = ux * rx
        iz = uz * rz
        ox = ux * (rx + stroke_w)
        oz = uz * (rz + stroke_w)
        if top_clip is not None:
            iz = min(iz, top_clip * rz)
            oz = min(oz, top_clip * rz + stroke_w * 0.7)
        if bottom_clip is not None:
            iz = max(iz, bottom_clip * rz)
            oz = max(oz, bottom_clip * rz - stroke_w * 0.7)
        p_in = _project_to_head(head_bvh, head_center_z, cx + ix, cz + iz, offset=offset)
        p_out = _project_to_head(head_bvh, head_center_z, cx + ox, cz + oz, offset=offset)
        inner_v.append(bm.verts.new(p_in))
        outer_v.append(bm.verts.new(p_out))

    for s in range(n_segs):
        sn = (s + 1) % n_segs
        bm.faces.new((inner_v[s], inner_v[sn], outer_v[sn], outer_v[s]))

    return bm


def _add_driver_visibility(
    obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    prop_name: str,
    target_index: int,
) -> None:
    """Drive hide_render & hide_viewport from an Armature integer custom property."""
    for dp in ("hide_render", "hide_viewport"):
        fcurve = obj.driver_add(dp)
        drv = fcurve.driver
        drv.type = "SCRIPTED"
        drv.use_self = False
        var = drv.variables.new()
        var.name = "val"
        var.targets[0].id = arm_obj
        var.targets[0].data_path = f'["{prop_name}"]'
        drv.expression = f"abs(val - {float(target_index)}) > 0.49"


def _add_driver_shapekey(
    key_block: bpy.types.ShapeKey,
    arm_obj: bpy.types.Object,
    prop_name: str,
) -> None:
    """Drive a ShapeKey's value (0..1) directly from an Armature custom property."""
    fcurve = key_block.driver_add("value")
    drv = fcurve.driver
    drv.type = "SCRIPTED"
    drv.use_self = False
    var = drv.variables.new()
    var.name = "val"
    var.targets[0].id = arm_obj
    var.targets[0].data_path = f'["{prop_name}"]'
    drv.expression = "clamp(val, 0.0, 1.0)"


def _merge_mesh_object(
    name: str,
    parts: list[tuple[bmesh.types.BMesh, bpy.types.Material]],
    collection: bpy.types.Collection,
    arm_obj: bpy.types.Object,
    bone_name: str = "head",
) -> bpy.types.Object:
    """Combine multiple procedural bmeshes with distinct materials into one clean face-state mesh."""
    combined = bmesh.new()
    mats: list[bpy.types.Material] = []
    mat_idx_map: dict[str, int] = {}

    for bm_part, mat in parts:
        if mat.name not in mat_idx_map:
            mat_idx_map[mat.name] = len(mats)
            mats.append(mat)
        m_idx = mat_idx_map[mat.name]

        vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
        for v in bm_part.verts:
            vert_map[v] = combined.verts.new(v.co)
        for f in bm_part.faces:
            nf = combined.faces.new([vert_map[v] for v in f.verts])
            nf.material_index = m_idx
            nf.smooth = True
        bm_part.free()

    mesh = bpy.data.meshes.new(name)
    combined.to_mesh(mesh)
    combined.free()
    for m in mats:
        mesh.materials.append(m)

    obj = bpy.data.objects.new(name, mesh)
    obj.visible_shadow = False
    collection.objects.link(obj)
    obj.parent = arm_obj
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    arm_mod = obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_deform_preserve_volume = True
    return obj


def _build_face_layer(
    prefix: str,
    head_bvh: "BVHTree",
    head_center_z: float,
    head_scale: float,
    arm_obj: bpy.types.Object,
    collection: bpy.types.Collection,
    cfg: dict,
) -> dict:
    """Build separate curved procedural face decal layer with driver-switched eyes/mouths & brow shape keys."""
    ink_mat = make_toon_material(f"{prefix}_face_ink", "#1A131A", flat_unlit=True)
    white_mat = make_toon_material(f"{prefix}_face_white", "#FFFDF7", flat_unlit=True)
    iris_mat = make_toon_material(f"{prefix}_face_iris", cfg.get("eye_iris_color", "#5C3522"), flat_unlit=True)
    iris_hi_mat = make_toon_material(f"{prefix}_face_iris_hi", cfg.get("eye_iris_light", "#945D3E"), flat_unlit=True)
    cavity_mat = make_toon_material(f"{prefix}_face_cavity", "#3E1520", flat_unlit=True)
    tongue_mat = make_toon_material(f"{prefix}_face_tongue", "#EE6F7F", flat_unlit=True)
    blush_mat = make_toon_material(f"{prefix}_face_blush", cfg.get("blush_color", "#F59886"), flat_unlit=True)
    blush_mark_mat = make_toon_material(f"{prefix}_face_blush_mark", cfg.get("blush_marks_color", "#DE6A58"), flat_unlit=True)

    sc = head_scale
    eye_x = 0.098 * sc if not cfg.get("eye_iris_color") else 0.102 * sc
    eye_z = 0.008 * sc if not cfg.get("eye_iris_color") else -0.004 * sc
    brow_z = 0.084 * sc
    mouth_z = -0.122 * sc

    Z_BLUSH = 0.0025 * sc
    Z_BASE = 0.0042 * sc
    Z_IRIS = 0.0056 * sc
    Z_IRIS_HI = 0.0068 * sc
    Z_PUPIL = 0.0079 * sc
    Z_TOP = 0.0092 * sc
    Z_SPARK = 0.0102 * sc
    Z_BROW = 0.0108 * sc

    # Cheek blush ovals (+ optional diagonal blush marks when configured)
    blush_parts = []
    for sx in (1.0, -1.0):
        bx = sx * 0.170 * sc
        bz = -0.058 * sc if not cfg.get("eye_iris_color") else -0.064 * sc
        blush_parts.append((
            _build_curved_patch_bmesh(head_bvh, head_center_z, bx, bz, 0.044 * sc, 0.024 * sc, Z_BLUSH),
            blush_mat,
        ))
        if cfg.get("blush_marks_color"):
            for k in (-1, 0, 1):
                tx = bx + k * 0.014 * sc
                pts_tick = [
                    (tx - 0.005 * sc, bz - 0.007 * sc),
                    (tx + 0.005 * sc, bz + 0.007 * sc),
                ]
                blush_parts.append((
                    _build_curved_ribbon_bmesh(head_bvh, head_center_z, pts_tick, 0.0026 * sc, Z_BASE),
                    blush_mark_mat,
                ))
    blush_obj = _merge_mesh_object(f"{prefix}_face_blush", blush_parts, collection, arm_obj)

    # Optional forehead bindi / tilak dot
    bindi_color = cfg.get("bindi", False)
    bindi_obj = None
    if bindi_color:
        b_col = bindi_color if isinstance(bindi_color, str) else "#E63329"
        bindi_mat = make_toon_material(f"{prefix}_face_bindi", b_col, flat_unlit=True)
        bm_bindi = _build_curved_patch_bmesh(
            head_bvh, head_center_z, 0.0, 0.098 * sc, 0.0135 * sc, 0.0135 * sc, Z_TOP, n_radial=24, n_rings=3
        )
        bindi_obj = _merge_mesh_object(f"{prefix}_face_bindi", [(bm_bindi, bindi_mat)], collection, arm_obj)

    # Procedural Eyebrows with Shape Keys (Basis, brow_lift, brow_angry) driven by Armature properties
    brow_objs: list[bpy.types.Object] = []
    for side, sx in (("L", 1.0), ("R", -1.0)):
        cx = sx * eye_x
        pts_base = [
            (cx - 0.046 * sc * sx, brow_z - 0.005 * sc),
            (cx - 0.016 * sc * sx, brow_z + 0.011 * sc),
            (cx + 0.018 * sc * sx, brow_z + 0.012 * sc),
            (cx + 0.046 * sc * sx, brow_z - 0.001 * sc),
        ]
        bm_brow = _build_curved_ribbon_bmesh(
            head_bvh, head_center_z, pts_base, 0.012 * sc, Z_BROW, taper_ends=True
        )
        brow_obj = _merge_mesh_object(f"{prefix}_brow_{side}", [(bm_brow, ink_mat)], collection, arm_obj)
        brow_obj.shape_key_add(name="Basis", from_mix=False)

        pts_lift = [
            (cx - 0.046 * sc * sx, brow_z + 0.022 * sc),
            (cx - 0.016 * sc * sx, brow_z + 0.041 * sc),
            (cx + 0.018 * sc * sx, brow_z + 0.043 * sc),
            (cx + 0.046 * sc * sx, brow_z + 0.025 * sc),
        ]
        bm_lift = _build_curved_ribbon_bmesh(
            head_bvh, head_center_z, pts_lift, 0.012 * sc, Z_BROW + 0.0004 * sc, taper_ends=True
        )
        sk_lift = brow_obj.shape_key_add(name="brow_lift", from_mix=False)
        for idx, v in enumerate(bm_lift.verts):
            if idx < len(sk_lift.data):
                sk_lift.data[idx].co = v.co
        bm_lift.free()
        _add_driver_shapekey(sk_lift, arm_obj, "brow_lift")

        pts_ang = [
            (cx - 0.046 * sc * sx, brow_z - 0.032 * sc),
            (cx - 0.016 * sc * sx, brow_z - 0.018 * sc),
            (cx + 0.018 * sc * sx, brow_z - 0.001 * sc),
            (cx + 0.048 * sc * sx, brow_z + 0.015 * sc),
        ]
        bm_ang = _build_curved_ribbon_bmesh(
            head_bvh, head_center_z, pts_ang, 0.0135 * sc, Z_BROW + 0.0004 * sc, taper_ends=True
        )
        sk_ang = brow_obj.shape_key_add(name="brow_angry", from_mix=False)
        for idx, v in enumerate(bm_ang.verts):
            if idx < len(sk_ang.data):
                sk_ang.data[idx].co = v.co
        bm_ang.free()
        _add_driver_shapekey(sk_ang, arm_obj, "brow_angry")

        brow_objs.append(brow_obj)

    # --- 5 EYE STATES (switched via Drivers on arm_obj["eye_state"]) ---
    eye_objs: dict[str, bpy.types.Object] = {}

    # 0: open (cartoon bold pupil by default, or multi-tone colored iris when eye_iris_color is set)
    has_colored_iris = bool(cfg.get("eye_iris_color"))
    parts_open = []
    for sx in (1.0, -1.0):
        cx = sx * eye_x
        if has_colored_iris:
            ix = cx - 0.003 * sx * sc
            iy = eye_z - 0.001 * sc
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, cx, eye_z, 0.052 * sc, 0.056 * sc, Z_BASE),
                white_mat,
            ))
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, ix, iy, 0.040 * sc, 0.044 * sc, Z_IRIS),
                iris_mat,
            ))
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, ix, iy - 0.014 * sc, 0.029 * sc, 0.020 * sc, Z_IRIS_HI, top_clip=0.35),
                iris_hi_mat,
            ))
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, ix, iy + 0.002 * sc, 0.023 * sc, 0.026 * sc, Z_PUPIL),
                ink_mat,
            ))
            parts_open.append((
                _build_curved_ring_bmesh(head_bvh, head_center_z, cx, eye_z, 0.051 * sc, 0.055 * sc, 0.0062 * sc, Z_TOP),
                ink_mat,
            ))
            lash_pts = [
                (cx + dx * sc, eye_z + 0.024 * sc + 0.033 * sc * math.sqrt(max(0.0, 1.0 - (dx / 0.056) ** 2)))
                for dx in (-0.054, -0.040, -0.020, 0.0, 0.020, 0.040, 0.054)
            ]
            parts_open.append((
                _build_curved_ribbon_bmesh(head_bvh, head_center_z, lash_pts, 0.0068 * sc, Z_TOP),
                ink_mat,
            ))
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, ix - 0.015 * sc, iy + 0.016 * sc, 0.0125 * sc, 0.0135 * sc, Z_SPARK, n_radial=20, n_rings=2),
                white_mat,
            ))
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, ix + 0.014 * sc, iy - 0.016 * sc, 0.0062 * sc, 0.0065 * sc, Z_SPARK, n_radial=14, n_rings=2),
                white_mat,
            ))
        else:
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, cx, eye_z, 0.044 * sc, 0.052 * sc, Z_BASE),
                white_mat,
            ))
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, cx - 0.004 * sx * sc, eye_z - 0.002 * sc, 0.028 * sc, 0.036 * sc, Z_PUPIL),
                ink_mat,
            ))
            parts_open.append((
                _build_curved_ring_bmesh(head_bvh, head_center_z, cx, eye_z, 0.043 * sc, 0.051 * sc, 0.0055 * sc, Z_TOP),
                ink_mat,
            ))
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, cx - 0.013 * sx * sc, eye_z + 0.014 * sc, 0.0105 * sc, 0.0115 * sc, Z_SPARK, n_radial=18, n_rings=2),
                white_mat,
            ))
            parts_open.append((
                _build_curved_patch_bmesh(head_bvh, head_center_z, cx + 0.007 * sx * sc, eye_z - 0.014 * sc, 0.0055 * sc, 0.006 * sc, Z_SPARK, n_radial=14, n_rings=2),
                white_mat,
            ))
    eye_objs["open"] = _merge_mesh_object(f"{prefix}_eye_0_open", parts_open, collection, arm_obj)

    # 1: blink
    parts_blink = []
    for sx in (1.0, -1.0):
        cx = sx * eye_x
        pts = [
            (cx + dx * sc, eye_z - 0.004 * sc - 0.018 * sc * (1.0 - (dx / 0.050) ** 2))
            for dx in (-0.050, -0.030, -0.012, 0.0, 0.012, 0.030, 0.050)
        ]
        parts_blink.append((
            _build_curved_ribbon_bmesh(head_bvh, head_center_z, pts, 0.009 * sc, Z_PUPIL),
            ink_mat,
        ))
    eye_objs["blink"] = _merge_mesh_object(f"{prefix}_eye_1_blink", parts_blink, collection, arm_obj)

    # 2: happy-arc
    parts_happy = []
    for sx in (1.0, -1.0):
        cx = sx * eye_x
        pts = [
            (cx + dx * sc, eye_z - 0.008 * sc + 0.034 * sc * (1.0 - (dx / 0.050) ** 2))
            for dx in (-0.050, -0.030, -0.012, 0.0, 0.012, 0.030, 0.050)
        ]
        parts_happy.append((
            _build_curved_ribbon_bmesh(head_bvh, head_center_z, pts, 0.010 * sc, Z_PUPIL),
            ink_mat,
        ))
    eye_objs["happy-arc"] = _merge_mesh_object(f"{prefix}_eye_2_happy", parts_happy, collection, arm_obj)

    # 3: angry
    parts_angry = []
    for sx in (1.0, -1.0):
        cx = sx * eye_x
        parts_angry.append((
            _build_curved_patch_bmesh(
                head_bvh, head_center_z, cx, eye_z - 0.004 * sc, 0.048 * sc, 0.046 * sc, Z_BASE,
                angle_deg=-16.0 * sx, top_clip=0.35
            ),
            white_mat,
        ))
        parts_angry.append((
            _build_curved_patch_bmesh(
                head_bvh, head_center_z, cx - 0.004 * sx * sc, eye_z - 0.007 * sc, 0.030 * sc, 0.032 * sc, Z_IRIS,
                angle_deg=-16.0 * sx, top_clip=0.45
            ),
            iris_mat,
        ))
        parts_angry.append((
            _build_curved_patch_bmesh(
                head_bvh, head_center_z, cx - 0.004 * sx * sc, eye_z - 0.007 * sc, 0.017 * sc, 0.019 * sc, Z_PUPIL,
                angle_deg=-16.0 * sx, top_clip=0.45
            ),
            ink_mat,
        ))
        parts_angry.append((
            _build_curved_ring_bmesh(
                head_bvh, head_center_z, cx, eye_z - 0.004 * sc, 0.047 * sc, 0.045 * sc, 0.0055 * sc, Z_TOP,
                top_clip=0.35
            ),
            ink_mat,
        ))
        parts_angry.append((
            _build_curved_patch_bmesh(
                head_bvh, head_center_z, cx - 0.012 * sx * sc, eye_z + 0.001 * sc, 0.008 * sc, 0.008 * sc, Z_SPARK,
                n_radial=14, n_rings=2
            ),
            white_mat,
        ))
        lid_pts = [
            (cx - 0.054 * sx * sc, eye_z + 0.002 * sc),
            (cx, eye_z + 0.015 * sc),
            (cx + 0.054 * sx * sc, eye_z + 0.030 * sc),
        ]
        parts_angry.append((
            _build_curved_ribbon_bmesh(head_bvh, head_center_z, lid_pts, 0.009 * sc, Z_BROW),
            ink_mat,
        ))
    eye_objs["angry"] = _merge_mesh_object(f"{prefix}_eye_3_angry", parts_angry, collection, arm_obj)

    # 4: wide
    parts_wide = []
    for sx in (1.0, -1.0):
        cx = sx * eye_x
        parts_wide.append((
            _build_curved_patch_bmesh(head_bvh, head_center_z, cx, eye_z + 0.004 * sc, 0.058 * sc, 0.064 * sc, Z_BASE),
            white_mat,
        ))
        parts_wide.append((
            _build_curved_patch_bmesh(head_bvh, head_center_z, cx, eye_z + 0.002 * sc, 0.027 * sc, 0.031 * sc, Z_IRIS),
            iris_mat,
        ))
        parts_wide.append((
            _build_curved_patch_bmesh(head_bvh, head_center_z, cx, eye_z + 0.002 * sc, 0.015 * sc, 0.018 * sc, Z_PUPIL),
            ink_mat,
        ))
        parts_wide.append((
            _build_curved_ring_bmesh(head_bvh, head_center_z, cx, eye_z + 0.004 * sc, 0.057 * sc, 0.063 * sc, 0.0062 * sc, Z_TOP),
            ink_mat,
        ))
        parts_wide.append((
            _build_curved_patch_bmesh(head_bvh, head_center_z, cx - 0.010 * sx * sc, eye_z + 0.012 * sc, 0.009 * sc, 0.0095 * sc, Z_SPARK, n_radial=14, n_rings=2),
            white_mat,
        ))
    eye_objs["wide"] = _merge_mesh_object(f"{prefix}_eye_4_wide", parts_wide, collection, arm_obj)

    for state_name, idx in EYE_STATE_INDEX.items():
        _add_driver_visibility(eye_objs[state_name], arm_obj, "eye_state", idx)

    # --- 6 MOUTH STATES (switched via Drivers on arm_obj["mouth_state"]) ---
    mouth_objs: dict[str, bpy.types.Object] = {}

    # 0: closed
    closed_pts = [
        (-0.040 * sc, mouth_z + 0.003 * sc),
        (-0.018 * sc, mouth_z - 0.002 * sc),
        (0.0, mouth_z - 0.003 * sc),
        (0.018 * sc, mouth_z - 0.002 * sc),
        (0.040 * sc, mouth_z + 0.003 * sc),
    ]
    mouth_objs["closed"] = _merge_mesh_object(
        f"{prefix}_mouth_0_closed",
        [(_build_curved_ribbon_bmesh(head_bvh, head_center_z, closed_pts, 0.0072 * sc, Z_PUPIL), ink_mat)],
        collection,
        arm_obj,
    )

    # 1: A
    parts_a = [
        (_build_curved_patch_bmesh(head_bvh, head_center_z, 0.0, mouth_z - 0.006 * sc, 0.048 * sc, 0.046 * sc, Z_BASE, top_clip=0.72), cavity_mat),
        (_build_curved_patch_bmesh(head_bvh, head_center_z, 0.0, mouth_z + 0.014 * sc, 0.034 * sc, 0.014 * sc, Z_IRIS_HI, bottom_clip=-0.25), white_mat),
        (_build_curved_patch_bmesh(head_bvh, head_center_z, 0.0, mouth_z - 0.030 * sc, 0.030 * sc, 0.017 * sc, Z_IRIS_HI, top_clip=0.55), tongue_mat),
        (_build_curved_ring_bmesh(head_bvh, head_center_z, 0.0, mouth_z - 0.006 * sc, 0.047 * sc, 0.045 * sc, 0.0060 * sc, Z_TOP, top_clip=0.72), ink_mat),
    ]
    mouth_objs["A"] = _merge_mesh_object(f"{prefix}_mouth_1_A", parts_a, collection, arm_obj)

    # 2: E
    parts_e = [
        (_build_curved_patch_bmesh(head_bvh, head_center_z, 0.0, mouth_z, 0.064 * sc, 0.028 * sc, Z_BASE), cavity_mat),
        (_build_curved_patch_bmesh(head_bvh, head_center_z, 0.0, mouth_z + 0.011 * sc, 0.052 * sc, 0.010 * sc, Z_IRIS_HI), white_mat),
        (_build_curved_patch_bmesh(head_bvh, head_center_z, 0.0, mouth_z - 0.012 * sc, 0.046 * sc, 0.009 * sc, Z_IRIS_HI), white_mat),
        (_build_curved_ring_bmesh(head_bvh, head_center_z, 0.0, mouth_z, 0.063 * sc, 0.027 * sc, 0.0058 * sc, Z_TOP), ink_mat),
    ]
    mouth_objs["E"] = _merge_mesh_object(f"{prefix}_mouth_2_E", parts_e, collection, arm_obj)

    # 3: O
    parts_o = [
        (_build_curved_patch_bmesh(head_bvh, head_center_z, 0.0, mouth_z - 0.004 * sc, 0.029 * sc, 0.036 * sc, Z_BASE), cavity_mat),
        (_build_curved_patch_bmesh(head_bvh, head_center_z, 0.0, mouth_z - 0.020 * sc, 0.017 * sc, 0.012 * sc, Z_IRIS_HI, top_clip=0.4), tongue_mat),
        (_build_curved_ring_bmesh(head_bvh, head_center_z, 0.0, mouth_z - 0.004 * sc, 0.028 * sc, 0.035 * sc, 0.0062 * sc, Z_TOP), ink_mat),
    ]
    mouth_objs["O"] = _merge_mesh_object(f"{prefix}_mouth_3_O", parts_o, collection, arm_obj)

    # 4: M/B
    mb_pts = [
        (-0.045 * sc, mouth_z),
        (-0.022 * sc, mouth_z + 0.001 * sc),
        (0.0, mouth_z),
        (0.022 * sc, mouth_z + 0.001 * sc),
        (0.045 * sc, mouth_z),
    ]
    parts_mb = [
        (_build_curved_ribbon_bmesh(head_bvh, head_center_z, mb_pts, 0.0090 * sc, Z_PUPIL, taper_ends=False), ink_mat),
        (_build_curved_ribbon_bmesh(head_bvh, head_center_z, [(-0.049 * sc, mouth_z - 0.009 * sc), (-0.044 * sc, mouth_z + 0.009 * sc)], 0.0042 * sc, Z_PUPIL), ink_mat),
        (_build_curved_ribbon_bmesh(head_bvh, head_center_z, [(0.044 * sc, mouth_z + 0.009 * sc), (0.049 * sc, mouth_z - 0.009 * sc)], 0.0042 * sc, Z_PUPIL), ink_mat),
    ]
    mouth_objs["M/B"] = _merge_mesh_object(f"{prefix}_mouth_4_MB", parts_mb, collection, arm_obj)

    # 5: smile (sweet soft upturned chibi smile)
    smile_pts = [
        (dx * sc, mouth_z - 0.008 * sc + 0.025 * sc * ((dx / 0.052) ** 2))
        for dx in (-0.052, -0.036, -0.018, 0.0, 0.018, 0.036, 0.052)
    ]
    parts_smile = [
        (_build_curved_ribbon_bmesh(head_bvh, head_center_z, smile_pts, 0.0072 * sc, Z_PUPIL), ink_mat),
        (_build_curved_ribbon_bmesh(head_bvh, head_center_z, [(-0.058 * sc, mouth_z + 0.020 * sc), (-0.048 * sc, mouth_z + 0.013 * sc)], 0.0040 * sc, Z_PUPIL), ink_mat),
        (_build_curved_ribbon_bmesh(head_bvh, head_center_z, [(0.048 * sc, mouth_z + 0.013 * sc), (0.058 * sc, mouth_z + 0.020 * sc)], 0.0040 * sc, Z_PUPIL), ink_mat),
    ]
    mouth_objs["smile"] = _merge_mesh_object(f"{prefix}_mouth_5_smile", parts_smile, collection, arm_obj)

    for state_name, idx in MOUTH_STATE_INDEX.items():
        _add_driver_visibility(mouth_objs[state_name], arm_obj, "mouth_state", idx)

    return {
        "blush": blush_obj,
        "bindi": bindi_obj,
        "brows": brow_objs,
        "eyes": eye_objs,
        "mouths": mouth_objs,
    }


def _append_hair_lock(
    bm_target: bmesh.types.BMesh,
    pts_3d: list[tuple[float, float, float]],
    radii: list[float],
    head_center: Vector,
    flatten_n: float = 0.50,
    n_segs: int = 12,
) -> None:
    """Append a smooth curved tapered hair lock lofted along pts_3d into bm_target."""
    pts = [Vector(p) for p in pts_3d]
    rings: list[list[bmesh.types.BMVert]] = []

    for i, pt in enumerate(pts):
        if i == 0:
            tangent = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            tangent = (pts[-1] - pts[-2]).normalized()
        else:
            tangent = (pts[i + 1] - pts[i - 1]).normalized()

        out_dir = (pt - head_center)
        if out_dir.length < 1e-4:
            out_dir = Vector((0.0, 0.0, 1.0))
        out_dir.normalize()
        side_dir = tangent.cross(out_dir)
        if side_dir.length < 1e-4:
            side_dir = Vector((1.0, 0.0, 0.0))
        else:
            side_dir.normalize()
        ortho_out = side_dir.cross(tangent).normalized()

        r = float(radii[i])
        ring: list[bmesh.types.BMVert] = []
        for s in range(n_segs):
            ang = 2.0 * math.pi * s / n_segs
            offset = (side_dir * math.cos(ang) * r) + (ortho_out * math.sin(ang) * r * flatten_n)
            ring.append(bm_target.verts.new(pt + offset))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(n_segs):
            sn = (s + 1) % n_segs
            bm_target.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    # Close base and sharp-rounded tip
    c_base = bm_target.verts.new(pts[0])
    for s in range(n_segs):
        sn = (s + 1) % n_segs
        bm_target.faces.new((c_base, rings[0][sn], rings[0][s]))
    tip_pt = pts[-1] + (pts[-1] - pts[-2]).normalized() * max(0.008, radii[-1] * 0.9)
    c_tip = bm_target.verts.new(tip_pt)
    for s in range(n_segs):
        sn = (s + 1) % n_segs
        bm_target.faces.new((c_tip, rings[-1][s], rings[-1][sn]))


def _add_hair(
    prefix: str,
    hair_cfg: dict | str,
    head_center_z: float,
    head_rx: float,
    head_ry: float,
    head_rz: float,
    has_hat: bool,
    collection: bpy.types.Collection,
    arm_obj: bpy.types.Object,
    outline_thickness: float,
    outline_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    style = hair_cfg.get("style", "tuft") if isinstance(hair_cfg, dict) else str(hair_cfg)
    color = hair_cfg.get("color", "#4B3022") if isinstance(hair_cfg, dict) else "#4B3022"
    if not style or style == "bald":
        return []

    hair_mat = make_toon_material(f"{prefix}_hair_mat", color, highlight_boost=0.10)
    objs: list[bpy.types.Object] = []

    if style == "spiky_tousled":
        # Watertight sculpted base hair dome with generous fluffy crown volume and seamless hairline
        bm_cap = _make_quad_sphere_bmesh((head_rx * 1.08, head_ry * 1.10, head_rz * 1.10), cuts=4)
        for v in bm_cap.verts:
            if v.co.y < 0.08 * head_ry and v.co.z < 0.42 * head_rz:
                v.co.x *= 0.82
                v.co.y = max(v.co.y, 0.05 * head_ry)
                v.co.z = max(v.co.z, -0.30 * head_rz)
            if v.co.z > 0.25 * head_rz:
                v.co.z += 0.048 * head_rz
            v.co.z += head_center_z
        bmesh.ops.recalc_face_normals(bm_cap, faces=bm_cap.faces)
        cap_obj = _create_mesh_object(f"{prefix}_hair_cap", bm_cap, collection, hair_mat, smooth=True)
        _bind_to_armature(
            cap_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat, subsurf_levels=1
        )
        objs.append(cap_obj)

        # Unified sculpted fluffy lock layer (bangs, crown spikes, side fluffs, sideburns & back locks)
        bm_locks = bmesh.new()
        hc = Vector((0.0, 0.0, head_center_z))
        r_x, r_y, r_z = head_rx, head_ry, head_rz

        def _surf(ax_deg: float, el_deg: float, rad_scale: float = 1.0) -> tuple[float, float, float]:
            ax = math.radians(ax_deg)
            el = math.radians(el_deg)
            ce = math.cos(el)
            px = math.sin(ax) * ce * r_x * rad_scale
            py = -math.cos(ax) * ce * r_y * rad_scale
            pz = head_center_z + math.sin(el) * r_z * rad_scale
            return (px, py, pz)

        # 1. Lush soft curved front bangs arching cleanly above eyebrows & red bindi
        bang_specs = [
            ((-56, 54), (-52, 38), (-47, 22), 0.080),
            ((-36, 60), (-31, 43), (-24, 27), 0.088),
            ((-16, 62), (-12, 46), (-6, 31), 0.082),
            ((6, 62), (10, 46), (17, 31), 0.080),
            ((27, 60), (31, 43), (36, 27), 0.088),
            ((48, 54), (52, 38), (55, 22), 0.080),
        ]
        for p0, p1, p2, br in bang_specs:
            pts = [_surf(*p0, 1.06), _surf(*p1, 1.11), _surf(*p2, 1.06)]
            _append_hair_lock(bm_locks, pts, [br, br * 0.72, 0.008], hc, flatten_n=0.48, n_segs=14)

        # 2. Expressive fluffy top-crown silhouette spikes matching reference hair silhouette
        top_specs = [
            ((-12, 72), (-24, 86), (-42, 94), 0.092, 1.28),
            ((8, 74), (16, 92), (4, 102), 0.098, 1.33),
            ((28, 68), (44, 78), (60, 82), 0.092, 1.28),
            ((-36, 64), (-52, 72), (-70, 74), 0.088, 1.25),
            ((0, 58), (6, 74), (-14, 84), 0.088, 1.22),
        ]
        for p0, p1, p2, br, r_tip in top_specs:
            pts = [_surf(*p0, 1.06), _surf(*p1, 1.18), _surf(*p2, r_tip)]
            _append_hair_lock(bm_locks, pts, [br, br * 0.76, 0.009], hc, flatten_n=0.55, n_segs=14)

        # 3. Fluffy fanned side tufts above ears + soft sideburn locks
        for sx in (1.0, -1.0):
            side_tufts = [
                ((68 * sx, 52), (84 * sx, 56), (98 * sx, 58), 0.086, 1.28),
                ((72 * sx, 38), (92 * sx, 40), (106 * sx, 38), 0.084, 1.28),
                ((74 * sx, 24), (92 * sx, 24), (104 * sx, 16), 0.078, 1.23),
                ((64 * sx, 26), (69 * sx, 12), (71 * sx, -4), 0.052, 1.07),
            ]
            for p0, p1, p2, br, r_tip in side_tufts:
                pts = [_surf(*p0, 1.05), _surf(*p1, 1.15), _surf(*p2, r_tip)]
                _append_hair_lock(bm_locks, pts, [br, br * 0.72, 0.008], hc, flatten_n=0.50, n_segs=14)

        # 4. Back crown & nape volume for clean 3/4 views
        back_specs = [
            ((135, 58), (138, 40), (140, 14), 0.092),
            ((165, 62), (166, 42), (168, 12), 0.096),
            ((-165, 62), (-166, 42), (-168, 12), 0.096),
            ((-135, 58), (-138, 40), (-140, 14), 0.092),
            ((118, 42), (124, 22), (128, -4), 0.086),
            ((-118, 42), (-124, 22), (-128, -4), 0.086),
        ]
        for p0, p1, p2, br in back_specs:
            pts = [_surf(*p0, 1.06), _surf(*p1, 1.14), _surf(*p2, 1.11)]
            _append_hair_lock(bm_locks, pts, [br, br * 0.74, 0.010], hc, flatten_n=0.55, n_segs=14)

        bmesh.ops.recalc_face_normals(bm_locks, faces=bm_locks.faces)
        locks_obj = _create_mesh_object(f"{prefix}_hair_locks", bm_locks, collection, hair_mat, smooth=True)
        _bind_to_armature(
            locks_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.50, outline_mat=outline_mat, subsurf_levels=1
        )
        objs.append(locks_obj)
        return objs

    # Back/top hair cap hugging upper/back cranium for other styles ('tuft', 'side_part', 'curly')
    bm = _make_quad_sphere_bmesh((head_rx * 1.03, head_ry * 1.04, head_rz * 1.03), cuts=4)
    keep_verts = []
    for v in bm.verts:
        # Carve out front face region so hair wraps cleanly around back/top/temples
        is_front_face = v.co.y < -0.02 * head_ry and v.co.z < (0.36 if has_hat else 0.44) * head_rz
        if is_front_face:
            v.co.y = max(v.co.y, -0.01 * head_ry)
            v.co.z = max(v.co.z, (0.38 if has_hat else 0.46) * head_rz)
        if v.co.z < -0.45 * head_rz and v.co.y < 0.08 * head_ry:
            v.co.z = -0.45 * head_rz
        v.co.z += head_center_z
        keep_verts.append(v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cap_obj = _create_mesh_object(f"{prefix}_hair_cap", bm, collection, hair_mat, smooth=True)
    _bind_to_armature(cap_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat)
    objs.append(cap_obj)

    # Front stylized hair tuft(s) / swoosh peeking below hat brim or on forehead
    if style in ("tuft", "side_part"):
        tuft_specs = [
            (0.05 * head_rx, -0.84 * head_ry, head_center_z + (0.68 if has_hat else 0.80) * head_rz, (0.11, 0.085, 0.055), (0.3, 0.2, -0.3)),
            (-0.07 * head_rx, -0.80 * head_ry, head_center_z + (0.64 if has_hat else 0.74) * head_rz, (0.085, 0.070, 0.048), (0.25, -0.25, 0.2)),
        ]
        if style == "side_part":
            tuft_specs = [
                (-0.08 * head_rx, -0.82 * head_ry, head_center_z + (0.66 if has_hat else 0.76) * head_rz, (0.13, 0.08, 0.050), (0.2, -0.35, 0.2)),
            ]
        for idx, (tx, ty, tz, sc_xyz, rot_xyz) in enumerate(tuft_specs):
            bm_t = _make_quad_sphere_bmesh(sc_xyz, cuts=2)
            bmesh.ops.rotate(bm_t, verts=bm_t.verts, matrix=Euler(rot_xyz).to_matrix())
            bmesh.ops.translate(bm_t, verts=bm_t.verts, vec=(tx, ty, tz))
            t_obj = _create_mesh_object(f"{prefix}_hair_tuft_{idx}", bm_t, collection, hair_mat, smooth=True)
            _bind_to_armature(t_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.7, outline_mat=outline_mat)
            objs.append(t_obj)
    elif style == "curly":
        for idx, ang in enumerate((-0.7, -0.35, 0.0, 0.35, 0.7)):
            bm_c = _make_quad_sphere_bmesh((0.068, 0.068, 0.065), cuts=2)
            px = math.sin(ang) * head_rx * 0.85
            py = -math.cos(ang) * head_ry * 0.85
            pz = head_center_z + (0.52 if has_hat else 0.72) * head_rz
            bmesh.ops.translate(bm_c, verts=bm_c.verts, vec=(px, py, pz))
            c_obj = _create_mesh_object(f"{prefix}_hair_curl_{idx}", bm_c, collection, hair_mat, smooth=True)
            _bind_to_armature(c_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.7, outline_mat=outline_mat)
            objs.append(c_obj)

    return objs


def _add_accessories(
    prefix: str,
    cfg: dict,
    head_center_z: float,
    head_rx: float,
    head_ry: float,
    head_rz: float,
    chest_z: float,
    collection: bpy.types.Collection,
    arm_obj: bpy.types.Object,
    outline_thickness: float,
    outline_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Create configurable hat, headband, and scarf accessories skinned to the Armature."""
    objs: list[bpy.types.Object] = []

    hat = cfg.get("hat")
    if hat:
        hat_type = hat.get("type", "cap") if isinstance(hat, dict) else str(hat)
        hat_color = hat.get("color", "#2C4159") if isinstance(hat, dict) else "#2C4159"
        accent_color = hat.get("accent", "#DE5947") if isinstance(hat, dict) else "#DE5947"
        hat_mat = make_toon_material(f"{prefix}_hat_mat", hat_color)
        acc_mat = make_toon_material(f"{prefix}_hat_accent_mat", accent_color)

        if hat_type == "tophat":
            tilt = Euler((math.radians(8.0), math.radians(-6.0), 0.0)).to_matrix()
            base_z = head_center_z + head_rz * 0.78
            # Curved brim
            bm_brim = bmesh.new()
            bmesh.ops.create_cone(
                bm_brim, cap_ends=True, cap_tris=False, segments=48,
                radius1=head_rx * 1.18, radius2=head_rx * 1.15, depth=0.032
            )
            bmesh.ops.rotate(bm_brim, verts=bm_brim.verts, matrix=tilt)
            bmesh.ops.translate(bm_brim, verts=bm_brim.verts, vec=(0.0, 0.0, base_z))
            brim_obj = _create_mesh_object(f"{prefix}_tophat_brim", bm_brim, collection, hat_mat, smooth=True)
            _bind_to_armature(brim_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.8, outline_mat=outline_mat, bevel_width=0.008)

            # Flared crown
            bm_cr = bmesh.new()
            _loft_rings(
                bm_cr,
                [
                    (Vector((0.0, 0.0, 0.0)), head_rx * 0.72, head_ry * 0.74, 48),
                    (Vector((0.0, 0.0, 0.14)), head_rx * 0.75, head_ry * 0.77, 48),
                    (Vector((0.0, 0.0, 0.28)), head_rx * 0.82, head_ry * 0.84, 48),
                ],
            )
            bmesh.ops.rotate(bm_cr, verts=bm_cr.verts, matrix=tilt)
            bmesh.ops.translate(bm_cr, verts=bm_cr.verts, vec=(0.0, 0.0, base_z + 0.01))
            cr_obj = _create_mesh_object(f"{prefix}_tophat_crown", bm_cr, collection, hat_mat, smooth=True)
            _bind_to_armature(cr_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat, bevel_width=0.010)

            # Gold/ribbon band
            bm_bd = bmesh.new()
            _loft_rings(
                bm_bd,
                [
                    (Vector((0.0, 0.0, 0.012)), head_rx * 0.74, head_ry * 0.76, 48),
                    (Vector((0.0, 0.0, 0.068)), head_rx * 0.75, head_ry * 0.77, 48),
                ],
            )
            bmesh.ops.rotate(bm_bd, verts=bm_bd.verts, matrix=tilt)
            bmesh.ops.translate(bm_bd, verts=bm_bd.verts, vec=(0.0, 0.0, base_z + 0.01))
            bd_obj = _create_mesh_object(f"{prefix}_tophat_band", bm_bd, collection, acc_mat, smooth=True)
            _bind_to_armature(bd_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.55, outline_mat=outline_mat)
            objs.extend([brim_obj, cr_obj, bd_obj])

        elif hat_type == "beanie":
            tilt = Euler((math.radians(-10.0), 0.0, 0.0)).to_matrix()
            bm_b = _make_quad_sphere_bmesh((head_rx * 1.07, head_ry * 1.07, head_rz * 0.96), cuts=3)
            for v in bm_b.verts:
                if v.co.z < 0.06 * head_rz:
                    v.co.z = 0.06 * head_rz
            bmesh.ops.rotate(bm_b, verts=bm_b.verts, matrix=tilt)
            bmesh.ops.translate(bm_b, verts=bm_b.verts, vec=(0.0, 0.02, head_center_z + 0.04))
            b_obj = _create_mesh_object(f"{prefix}_beanie", bm_b, collection, hat_mat, smooth=True)
            _bind_to_armature(b_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat)

            bm_pom = _make_quad_sphere_bmesh((0.075, 0.075, 0.070), cuts=2)
            bmesh.ops.translate(bm_pom, verts=bm_pom.verts, vec=(0.0, 0.06, head_center_z + head_rz + 0.085))
            p_obj = _create_mesh_object(f"{prefix}_beanie_pom", bm_pom, collection, acc_mat, smooth=True)
            _bind_to_armature(p_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.75, outline_mat=outline_mat)
            objs.extend([b_obj, p_obj])

        else:
            # Chunky stylized baseball / conductor cap perched cleanly above eyebrows
            tilt = Euler((math.radians(-12.0), 0.0, 0.0)).to_matrix()
            bm_cap = _make_quad_sphere_bmesh((head_rx * 1.06, head_ry * 1.06, head_rz * 0.90), cuts=4)
            for v in bm_cap.verts:
                if v.co.z < 0.18 * head_rz:
                    v.co.z = 0.18 * head_rz
            bmesh.ops.rotate(bm_cap, verts=bm_cap.verts, matrix=tilt)
            bmesh.ops.translate(bm_cap, verts=bm_cap.verts, vec=(0.0, 0.025, head_center_z + 0.088))
            cap_obj = _create_mesh_object(f"{prefix}_cap_dome", bm_cap, collection, hat_mat, smooth=True)
            _bind_to_armature(cap_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat, subsurf_levels=1)

            # Curved thick visor brim
            bm_vis = bmesh.new()
            bmesh.ops.create_cone(
                bm_vis, cap_ends=True, cap_tris=False, segments=48,
                radius1=head_rx * 0.80, radius2=head_rx * 0.77, depth=0.026
            )
            bmesh.ops.scale(bm_vis, verts=bm_vis.verts, vec=(0.94, 0.94, 1.0))
            bmesh.ops.rotate(bm_vis, verts=bm_vis.verts, matrix=Euler((math.radians(-16.0), 0.0, 0.0)).to_matrix())
            bmesh.ops.translate(bm_vis, verts=bm_vis.verts, vec=(0.0, -head_ry * 0.84, head_center_z + head_rz * 0.56))
            vis_obj = _create_mesh_object(f"{prefix}_cap_visor", bm_vis, collection, acc_mat, smooth=True)
            _bind_to_armature(vis_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.75, outline_mat=outline_mat, bevel_width=0.008)

            bm_btn = _make_quad_sphere_bmesh((0.032, 0.032, 0.022), cuts=2)
            bmesh.ops.translate(bm_btn, verts=bm_btn.verts, vec=(0.0, 0.070, head_center_z + head_rz * 1.10))
            btn_obj = _create_mesh_object(f"{prefix}_cap_button", bm_btn, collection, acc_mat, smooth=True)
            _bind_to_armature(btn_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.55, outline_mat=outline_mat)
            objs.extend([cap_obj, vis_obj, btn_obj])

    # Headband (configurable forehead band + side knot)
    headband = cfg.get("headband")
    if headband:
        hb_color = headband.get("color", "#E05A47") if isinstance(headband, dict) else str(headband)
        hb_mat = make_toon_material(f"{prefix}_headband_mat", hb_color)
        bm_hb = bmesh.new()
        _loft_rings(
            bm_hb,
            [
                (Vector((0.0, 0.0, head_center_z + head_rz * 0.42)), head_rx * 0.96, head_ry * 0.96, 36),
                (Vector((0.0, 0.0, head_center_z + head_rz * 0.56)), head_rx * 0.91, head_ry * 0.91, 36),
            ],
            cap_bottom=False,
            cap_top=False,
        )
        hb_obj = _create_mesh_object(f"{prefix}_headband", bm_hb, collection, hb_mat, smooth=True)
        _bind_to_armature(hb_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.65, outline_mat=outline_mat)

        # Cute side knot + trailing tails
        bm_knot = _make_quad_sphere_bmesh((0.042, 0.036, 0.036), cuts=2)
        bmesh.ops.translate(bm_knot, verts=bm_knot.verts, vec=(head_rx * 0.92, 0.04, head_center_z + head_rz * 0.49))
        k_obj = _create_mesh_object(f"{prefix}_headband_knot", bm_knot, collection, hb_mat, smooth=True)
        _bind_to_armature(k_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.55, outline_mat=outline_mat)
        objs.extend([hb_obj, k_obj])

    # Scarf (cozy neck wrap + sculpted front tail)
    scarf = cfg.get("scarf")
    if scarf:
        sc_color = scarf if isinstance(scarf, str) else "#DF5342"
        sc_mat = make_toon_material(f"{prefix}_scarf_mat", sc_color)
        bm_tor = bmesh.new()
        major_r, minor_r = 0.145, 0.052
        n_maj, n_min = 32, 12
        rings = []
        for i in range(n_maj):
            phi = 2.0 * math.pi * i / n_maj
            cx = major_r * math.cos(phi)
            cy = major_r * math.sin(phi)
            rad = Vector((math.cos(phi), math.sin(phi), 0.0))
            up = Vector((0.0, 0.0, 1.0))
            ring = []
            for j in range(n_min):
                th = 2.0 * math.pi * j / n_min
                pt = Vector((cx, cy, chest_z + 0.14)) + (rad * math.cos(th) + up * math.sin(th)) * minor_r
                ring.append(bm_tor.verts.new(pt))
            rings.append(ring)
        for i in range(n_maj):
            r0, r1 = rings[i], rings[(i + 1) % n_maj]
            for j in range(n_min):
                jn = (j + 1) % n_min
                bm_tor.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
        bmesh.ops.recalc_face_normals(bm_tor, faces=bm_tor.faces)
        tor_obj = _create_mesh_object(f"{prefix}_scarf_ring", bm_tor, collection, sc_mat, smooth=True)
        _bind_to_armature(tor_obj, arm_obj, "chest", outline_thickness=outline_thickness * 0.80, outline_mat=outline_mat)

        bm_tail = bmesh.new()
        _loft_rings(
            bm_tail,
            [
                (Vector((0.075, -0.145, chest_z + 0.11)), 0.045, 0.022, 16),
                (Vector((0.088, -0.172, chest_z + 0.01)), 0.050, 0.020, 16),
                (Vector((0.095, -0.180, chest_z - 0.11)), 0.056, 0.018, 16),
            ],
        )
        tail_obj = _create_mesh_object(f"{prefix}_scarf_tail", bm_tail, collection, sc_mat, smooth=True)
        _bind_to_armature(tail_obj, arm_obj, "chest", outline_thickness=outline_thickness * 0.70, outline_mat=outline_mat)
        objs.extend([tor_obj, tail_obj])

    return objs


def make_character(
    name_or_config: str | Path | dict,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    overrides: dict | None = None,
    collection: bpy.types.Collection | None = None,
) -> dict:
    """Build a chunky stylized Armature character with JSON config and driver-switched face layer."""
    cfg = load_character_config(name_or_config, overrides=overrides)
    name = str(cfg.get("name", "character"))
    if overrides and overrides.get("name"):
        name = str(overrides["name"])

    col = _ensure_collection(name, parent_collection=collection)
    outline_thickness = float(cfg.get("outline_thickness", 0.0085))
    outline_mat = get_outline_material()

    props = cfg["proportions"]
    total_h = float(props.get("height", 1.50))
    head_ratio = float(props.get("head_ratio", 0.40))
    chub = float(props.get("chub", 1.0))

    # Proportional vertical layout (head = 40% of total height, soles strictly at Z = 0.0)
    head_h = total_h * head_ratio           # 0.60 m
    head_rz = head_h * 0.50                 # 0.30 m
    head_rx = head_rz * 1.05 * chub         # 0.315 m
    head_ry = head_rz * 0.95 * chub         # 0.285 m
    head_center_z = total_h - head_rz       # 1.20 m

    body_h = total_h - head_h               # 0.90 m
    ankle_z = body_h * 0.14                 # 0.126 m
    hip_z = body_h * 0.52                   # 0.468 m
    spine_z = body_h * 0.69                 # 0.621 m
    chest_z = body_h * 0.85                 # 0.765 m
    neck_z = body_h * 1.00                  # 0.900 m
    shoulder_z = body_h * 0.92              # 0.828 m
    shoulder_x = 0.195 * chub
    hip_x = 0.102 * chub

    # 1. Create Armature with proper spine, head, arm, and leg bones
    arm_data = bpy.data.armatures.new(f"{name}_Armature")
    arm_obj = bpy.data.objects.new(name, arm_data)
    arm_obj.location = tuple(position)
    arm_obj.rotation_mode = "XYZ"
    col.objects.link(arm_obj)

    # Driver control properties on Armature (0..4 eyes, 0..5 mouths, 0..1 brow shape keys)
    arm_obj["eye_state"] = 0
    arm_obj["mouth_state"] = 5
    arm_obj["brow_lift"] = 0.0
    arm_obj["brow_angry"] = 0.0

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def _add_bone(bname: str, head_co, tail_co, parent_bone=None, use_connect: bool = False, roll_vec=(0.0, 1.0, 0.0)):
        b = eb.new(bname)
        b.head = Vector(head_co)
        b.tail = Vector(tail_co)
        b.align_roll(Vector(roll_vec))
        if parent_bone is not None:
            b.parent = parent_bone
            b.use_connect = use_connect
        return b

    b_root = _add_bone("root", (0, 0, 0), (0, 0, 0.15), roll_vec=(0.0, -1.0, 0.0))
    b_hips = _add_bone("hips", (0, 0, hip_z), (0, 0, spine_z), b_root, roll_vec=(0.0, -1.0, 0.0))
    b_spine = _add_bone("spine", (0, 0, spine_z), (0, 0, chest_z), b_hips, use_connect=True, roll_vec=(0.0, -1.0, 0.0))
    b_chest = _add_bone("chest", (0, 0, chest_z), (0, 0, neck_z), b_spine, use_connect=True, roll_vec=(0.0, -1.0, 0.0))
    b_neck = _add_bone("neck", (0, 0, neck_z), (0, 0, neck_z + 0.06), b_chest, use_connect=True, roll_vec=(0.0, -1.0, 0.0))
    _add_bone("head", (0, 0, neck_z + 0.06), (0, 0, total_h), b_neck, use_connect=True, roll_vec=(0.0, -1.0, 0.0))

    # Relaxed natural rest arm chain (tucked cleanly into rounded shoulder slope)
    arm_coords = {}
    for side, sx in (("L", 1.0), ("R", -1.0)):
        sh_head = Vector((sx * 0.095 * chub, 0.0, shoulder_z - 0.025))
        ua_head = Vector((sx * (shoulder_x - 0.030 * chub), 0.0, shoulder_z - 0.032))
        el_pos = Vector((sx * (shoulder_x + 0.052), -0.020, shoulder_z - 0.192))
        wr_pos = Vector((sx * (shoulder_x + 0.102), -0.062, shoulder_z - 0.354))
        hd_tail = Vector((sx * (shoulder_x + 0.118), -0.078, shoulder_z - 0.432))
        arm_coords[side] = (ua_head, el_pos, wr_pos, hd_tail)

        b_sh = _add_bone(f"shoulder.{side}", sh_head, ua_head, b_chest)
        b_ua = _add_bone(f"upper_arm.{side}", ua_head, el_pos, b_sh, use_connect=True)
        b_fa = _add_bone(f"forearm.{side}", el_pos, wr_pos, b_ua, use_connect=True)
        _add_bone(f"hand.{side}", wr_pos, hd_tail, b_fa, use_connect=True)

        # Leg chain (hip -> thigh -> shin -> foot)
        hp = Vector((sx * hip_x, 0.0, hip_z))
        kn = Vector((sx * hip_x, -0.015, (hip_z + ankle_z) * 0.5))
        ak = Vector((sx * hip_x, 0.0, ankle_z))
        ft = Vector((sx * hip_x, -0.14, 0.03))
        b_th = _add_bone(f"thigh.{side}", hp, kn, b_hips)
        b_sn = _add_bone(f"shin.{side}", kn, ak, b_th, use_connect=True)
        _add_bone(f"foot.{side}", ak, ft, b_sn, use_connect=True)

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    # 2. Materials
    outfit = cfg["outfit"]
    skin_mat = make_toon_material(f"{name}_skin_mat", cfg["skin_color"], rim_strength=0.24)
    ear_inner_mat = make_toon_material(f"{name}_ear_inner_mat", cfg.get("ear_inner_color", "#E29E80"), rim_strength=0.0)
    if outfit.get("plaid_stripe"):
        shirt_mat = make_toon_plaid_material(
            f"{name}_shirt_mat",
            base_color=outfit["shirt_color"],
            stripe_color=outfit["plaid_stripe"],
            cross_color=outfit.get("plaid_cross", outfit["plaid_stripe"]),
            scale=float(outfit.get("plaid_scale", 14.0)),
        )
    else:
        shirt_mat = make_toon_material(f"{name}_shirt_mat", outfit["shirt_color"])
    jacket_mat = make_toon_material(f"{name}_jacket_mat", outfit["jacket_color"])
    pants_mat = make_toon_material(f"{name}_pants_mat", outfit["pants_color"])
    shoes_mat = make_toon_material(f"{name}_shoes_mat", outfit["shoes_color"], highlight_boost=0.16)
    sole_mat = make_toon_material(f"{name}_sole_mat", outfit["sole_color"])
    belt_mat = make_toon_material(f"{name}_belt_mat", outfit["belt_color"])
    buckle_mat = make_toon_material(f"{name}_buckle_mat", outfit["buckle_color"], highlight_boost=0.28)
    glove_mat = make_toon_material(f"{name}_glove_mat", outfit.get("gloves_color", cfg["skin_color"]))

    # 3. Head, Ears (+ inner ear & optional earring), Nose, Hair, Accessories, and Separate Curved Face Layer
    head_obj, head_bvh = _make_head_mesh(
        name, head_center_z, head_rx, head_ry, head_rz, col, skin_mat, arm_obj, outline_thickness, outline_mat
    )

    # Stylized rounded ears with inner fold & optional stud earring
    earring_cfg = cfg.get("earring")
    for side, sx in (("L", 1.0), ("R", -1.0)):
        ex = sx * (head_rx * 0.96)
        ey = 0.015
        ez = head_center_z - 0.032 * head_rz
        bm_ear = _make_quad_sphere_bmesh((0.052, 0.028, 0.066), cuts=3)
        bmesh.ops.translate(bm_ear, verts=bm_ear.verts, vec=(ex, ey, ez))
        ear_obj = _create_mesh_object(f"{name}_ear_{side}", bm_ear, col, skin_mat, smooth=True)
        _bind_to_armature(ear_obj, arm_obj, "head", outline_thickness=outline_thickness * 0.72, outline_mat=outline_mat)

        # Warm inner ear concave shadow disc
        bm_in = _make_quad_sphere_bmesh((0.028, 0.010, 0.036), cuts=2)
        bmesh.ops.translate(bm_in, verts=bm_in.verts, vec=(ex + sx * 0.005, ey - 0.022, ez + 0.002))
        in_obj = _create_mesh_object(f"{name}_ear_in_{side}", bm_in, col, ear_inner_mat, smooth=True, cast_shadow=False)
        _bind_to_armature(in_obj, arm_obj, "head", outline_thickness=0.0)

        if earring_cfg:
            e_side = (earring_cfg.get("side", "L") if isinstance(earring_cfg, dict) else "L").upper()
            if e_side in (side, "BOTH"):
                e_col = earring_cfg.get("color", "#1A161D") if isinstance(earring_cfg, dict) else "#1A161D"
                e_mat = make_toon_material(f"{name}_earring_mat", e_col, flat_unlit=True)
                bm_stud = _make_quad_sphere_bmesh((0.014, 0.014, 0.014), cuts=2)
                bmesh.ops.translate(bm_stud, verts=bm_stud.verts, vec=(ex + sx * 0.012, ey - 0.024, ez - 0.038))
                stud_obj = _create_mesh_object(f"{name}_earring_{side}", bm_stud, col, e_mat, smooth=True, cast_shadow=False)
                _bind_to_armature(stud_obj, arm_obj, "head", outline_thickness=0.0)

    # Nose (cute cartoon button nose by default, or dainty bump when eye_iris_color/dainty set)
    is_dainty_nose = bool(cfg.get("eye_iris_color"))
    nose_dims = (0.015, 0.012, 0.011) if is_dainty_nose else (0.032, 0.026, 0.024)
    nose_off = 0.006 if is_dainty_nose else 0.014
    nose_ol = 0.0 if is_dainty_nose else outline_thickness * 0.50
    bm_nose = _make_quad_sphere_bmesh(nose_dims, cuts=3)
    nose_pos = _project_to_head(head_bvh, head_center_z, 0.0, -0.054 * (head_rz / 0.30), offset=nose_off)
    bmesh.ops.translate(bm_nose, verts=bm_nose.verts, vec=nose_pos)
    nose_obj = _create_mesh_object(f"{name}_nose", bm_nose, col, skin_mat, smooth=True, cast_shadow=not is_dainty_nose)
    _bind_to_armature(nose_obj, arm_obj, "head", outline_thickness=nose_ol, outline_mat=outline_mat)

    _add_hair(
        name, cfg.get("hair", {}), head_center_z, head_rx, head_ry, head_rz,
        bool(cfg.get("hat")), col, arm_obj, outline_thickness, outline_mat
    )
    _add_accessories(
        name, cfg, head_center_z, head_rx, head_ry, head_rz, chest_z, col, arm_obj, outline_thickness, outline_mat
    )

    face_dict = _build_face_layer(
        name, head_bvh, head_center_z, head_rz / 0.30, arm_obj, col, cfg
    )

    # 4. Neck, Torso, Outfit Layer, Pelvis Brief, Belt & Buckle
    bm_neck = bmesh.new()
    _loft_rings(
        bm_neck,
        [
            (Vector((0.0, 0.0, chest_z + 0.02)), 0.095 * chub, 0.088 * chub, 24),
            (Vector((0.0, 0.0, neck_z + 0.08)), 0.082 * chub, 0.078 * chub, 24),
        ],
    )
    neck_obj = _create_mesh_object(f"{name}_neck", bm_neck, col, skin_mat, smooth=True)
    _bind_to_armature(neck_obj, arm_obj, "neck", outline_thickness=outline_thickness * 0.75, outline_mat=outline_mat)

    # Shirt torso (chunky rounded pear silhouette weighted smoothly across hips / spine / chest)
    bm_torso = bmesh.new()
    torso_profile = [
        (hip_z + 0.01, 0.145 * chub, 0.125 * chub),
        (hip_z + 0.05, 0.194 * chub, 0.162 * chub),
        (spine_z - 0.03, 0.212 * chub, 0.178 * chub),
        (spine_z + 0.06, 0.205 * chub, 0.170 * chub),
        (chest_z + 0.02, 0.190 * chub, 0.156 * chub),
        (neck_z - 0.02, 0.145 * chub, 0.125 * chub),
        (neck_z + 0.015, 0.092 * chub, 0.088 * chub),
    ]
    _loft_rings(
        bm_torso,
        [(Vector((0.0, 0.0, z)), rx, ry, 28) for (z, rx, ry) in torso_profile],
    )
    torso_weights = {"hips": [], "spine": [], "chest": []}
    for v in bm_torso.verts:
        z = v.co.z
        if z <= spine_z:
            u = max(0.0, min(1.0, (z - hip_z) / max(1e-4, spine_z - hip_z)))
            torso_weights["hips"].append((v.index, 1.0 - u))
            torso_weights["spine"].append((v.index, u))
        else:
            u = max(0.0, min(1.0, (z - spine_z) / max(1e-4, chest_z - spine_z)))
            torso_weights["spine"].append((v.index, 1.0 - u))
            torso_weights["chest"].append((v.index, u))

    torso_obj = _create_mesh_object(f"{name}_torso", bm_torso, col, shirt_mat, smooth=True)
    _bind_to_armature(torso_obj, arm_obj, torso_weights, outline_thickness=outline_thickness, outline_mat=outline_mat)

    # Outer Jacket / Vest Layer OR Open Collared Plaid Shirt Detail
    style = outfit.get("style", "jacket")
    if style == "collared_shirt":
        # Open V-neck skin throat wedge descending cleanly from neck onto upper chest
        bm_v = bmesh.new()
        _loft_rings(
            bm_v,
            [
                (Vector((0.0, -0.145 * chub, chest_z + 0.03)), 0.016 * chub, 0.022 * chub, 16),
                (Vector((0.0, -0.105 * chub, neck_z - 0.015)), 0.064 * chub, 0.052 * chub, 16),
                (Vector((0.0, -0.045 * chub, neck_z + 0.025)), 0.084 * chub, 0.075 * chub, 16),
            ],
        )
        v_obj = _create_mesh_object(f"{name}_v_neck_skin", bm_v, col, skin_mat, smooth=True)
        _bind_to_armature(v_obj, arm_obj, "chest", outline_thickness=outline_thickness * 0.45, outline_mat=outline_mat)

        # Left & right folded shirt collar flaps framing the open V-neck
        for side, sx in (("L", 1.0), ("R", -1.0)):
            bm_col = bmesh.new()
            _loft_rings(
                bm_col,
                [
                    (Vector((sx * 0.022 * chub, -0.156 * chub, chest_z + 0.035)), 0.036 * chub, 0.014 * chub, 14),
                    (Vector((sx * 0.088 * chub, -0.128 * chub, neck_z - 0.022)), 0.046 * chub, 0.016 * chub, 14),
                    (Vector((sx * 0.095 * chub, -0.020 * chub, neck_z + 0.015)), 0.038 * chub, 0.022 * chub, 14),
                    (Vector((0.0, 0.072 * chub, neck_z + 0.020)), 0.055 * chub, 0.022 * chub, 14),
                ],
            )
            col_obj = _create_mesh_object(f"{name}_collar_{side}", bm_col, col, shirt_mat, smooth=True)
            _bind_to_armature(col_obj, arm_obj, "chest", outline_thickness=outline_thickness * 0.65, outline_mat=outline_mat)

        # Center button placket & 2 small crisp buttons
        bm_plack = bmesh.new()
        bmesh.ops.create_cube(bm_plack, size=1.0)
        bmesh.ops.scale(bm_plack, verts=bm_plack.verts, vec=(0.036, 0.016, 0.25))
        bmesh.ops.translate(bm_plack, verts=bm_plack.verts, vec=(0.0, -0.172 * chub, spine_z + 0.04))
        pl_obj = _create_mesh_object(f"{name}_placket", bm_plack, col, shirt_mat, smooth=False)
        _bind_to_armature(pl_obj, arm_obj, "spine", outline_thickness=outline_thickness * 0.45, outline_mat=outline_mat, bevel_width=0.005)

        btn_mat = make_toon_material(f"{name}_shirt_btn_mat", outfit.get("plaid_cross", "#2F8E85"))
        for b_idx, bz in enumerate((chest_z - 0.015, spine_z + 0.035)):
            bm_btn = _make_quad_sphere_bmesh((0.012, 0.008, 0.012), cuts=2)
            bmesh.ops.translate(bm_btn, verts=bm_btn.verts, vec=(0.0, -0.184 * chub, bz))
            btn_obj = _create_mesh_object(f"{name}_shirt_btn_{b_idx}", bm_btn, col, btn_mat, smooth=True)
            _bind_to_armature(btn_obj, arm_obj, "spine", outline_thickness=outline_thickness * 0.35, outline_mat=outline_mat)

    elif style in ("jacket", "vest", "sweater"):
        bm_jk = bmesh.new()
        jk_profile = [
            (hip_z + 0.060, 0.208 * chub, 0.175 * chub),
            (spine_z - 0.01, 0.226 * chub, 0.192 * chub),
            (spine_z + 0.06, 0.218 * chub, 0.184 * chub),
            (chest_z + 0.005, 0.202 * chub, 0.168 * chub),
            (chest_z + 0.038, 0.192 * chub, 0.160 * chub),
            (chest_z + 0.072, 0.178 * chub, 0.150 * chub),
            (neck_z - 0.028, 0.154 * chub, 0.135 * chub),
            (neck_z + 0.012, 0.112 * chub, 0.104 * chub),
        ]
        n_seg = 28
        jk_rings = []
        for z, rx, ry in jk_profile:
            ring = []
            for s in range(n_seg):
                ang = 2.0 * math.pi * s / n_seg
                px, py = rx * math.cos(ang), ry * math.sin(ang)
                if style in ("jacket", "vest") and py < -0.42 * ry and abs(px) < 0.064 * chub:
                    px = math.copysign(0.064 * chub, px if px != 0 else 1.0)
                    py = -math.sqrt(max(0.001, (1.0 - (px / rx) ** 2))) * ry
                ring.append(bm_jk.verts.new(Vector((px, py, z))))
            jk_rings.append(ring)
        for i in range(len(jk_rings) - 1):
            r0, r1 = jk_rings[i], jk_rings[i + 1]
            for s in range(n_seg):
                sn = (s + 1) % n_seg
                mid_x = 0.5 * (r0[s].co.x + r0[sn].co.x)
                mid_y = 0.5 * (r0[s].co.y + r0[sn].co.y)
                if style in ("jacket", "vest") and mid_y < -0.085 and abs(mid_x) < 0.056 * chub:
                    continue
                bm_jk.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
        bmesh.ops.recalc_face_normals(bm_jk, faces=bm_jk.faces)

        jk_weights = {"hips": [], "spine": [], "chest": []}
        for v in bm_jk.verts:
            z = v.co.z
            if z <= spine_z:
                u = max(0.0, min(1.0, (z - hip_z) / max(1e-4, spine_z - hip_z)))
                jk_weights["hips"].append((v.index, 1.0 - u))
                jk_weights["spine"].append((v.index, u))
            else:
                u = max(0.0, min(1.0, (z - spine_z) / max(1e-4, chest_z - spine_z)))
                jk_weights["spine"].append((v.index, 1.0 - u))
                jk_weights["chest"].append((v.index, u))

        jk_obj = _create_mesh_object(f"{name}_jacket", bm_jk, col, jacket_mat, smooth=True)
        _bind_to_armature(jk_obj, arm_obj, jk_weights, outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat)

    # Seamless Pants Pelvis / Hip Brief connecting both trouser legs smoothly up to the belt
    bm_pelvis = bmesh.new()
    _loft_rings(
        bm_pelvis,
        [
            (Vector((0.0, 0.0, hip_z - 0.065)), 0.128 * chub, 0.105 * chub, 24),
            (Vector((0.0, 0.0, hip_z - 0.015)), 0.188 * chub, 0.158 * chub, 24),
            (Vector((0.0, 0.0, hip_z + 0.055)), 0.204 * chub, 0.172 * chub, 24),
        ],
    )
    pelvis_obj = _create_mesh_object(f"{name}_pelvis", bm_pelvis, col, pants_mat, smooth=True)
    _bind_to_armature(pelvis_obj, arm_obj, "hips", outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat)

    # Belt + Brass Buckle clearly outside jacket hem/pants with zero Z-fighting
    bm_belt = bmesh.new()
    _loft_rings(
        bm_belt,
        [
            (Vector((0.0, 0.0, hip_z + 0.032)), 0.226 * chub, 0.192 * chub, 28),
            (Vector((0.0, 0.0, hip_z + 0.095)), 0.232 * chub, 0.196 * chub, 28),
        ],
    )
    belt_obj = _create_mesh_object(f"{name}_belt", bm_belt, col, belt_mat, smooth=True)
    _bind_to_armature(belt_obj, arm_obj, "hips", outline_thickness=outline_thickness * 0.65, outline_mat=outline_mat)

    bm_buck = bmesh.new()
    bmesh.ops.create_cube(bm_buck, size=1.0)
    bmesh.ops.scale(bm_buck, verts=bm_buck.verts, vec=(0.078, 0.032, 0.072))
    bmesh.ops.translate(bm_buck, verts=bm_buck.verts, vec=(0.0, -0.194 * chub, hip_z + 0.064))
    buck_obj = _create_mesh_object(f"{name}_buckle", bm_buck, col, buckle_mat, smooth=False)
    _bind_to_armature(buck_obj, arm_obj, "hips", outline_thickness=outline_thickness * 0.50, outline_mat=outline_mat, bevel_width=0.008)

    # 5. Short Thick Arms + Sleeves + Rounded Mitten Hands
    sleeve_mat = jacket_mat if style in ("jacket", "sweater") else shirt_mat
    for side, sx in (("L", 1.0), ("R", -1.0)):
        p_sh, p_el, p_wr, p_hd = arm_coords[side]
        arm_dir1 = (p_el - p_sh).normalized()
        arm_dir2 = (p_wr - p_el).normalized()
        arm_dir_mid = (arm_dir1 + arm_dir2).normalized()

        def _z_align_mat(d: Vector) -> Matrix:
            return Vector((0, 0, -1)).rotation_difference(d).to_matrix()

        r_arm = 0.068 * chub
        if style == "collared_shirt":
            # Short plaid sleeve (shoulder -> just above elbow) + bare skin forearm (elbow -> wrist)
            p_sl_end = p_sh.lerp(p_el, 0.92)
            bm_sl = bmesh.new()
            sl_pts = [
                (p_sh - arm_dir1 * 0.015, r_arm * 0.72, r_arm * 0.72, 18),
                (p_sh + arm_dir1 * 0.025, r_arm * 1.06, r_arm * 1.06, 18),
                (p_sh.lerp(p_sl_end, 0.55), r_arm * 1.12, r_arm * 1.12, 18),
                (p_sl_end, r_arm * 1.18, r_arm * 1.18, 18),
                (p_sl_end - arm_dir1 * 0.008, r_arm * 0.80, r_arm * 0.80, 18),
            ]
            sl_mats = [_z_align_mat(arm_dir1)] * 5
            _loft_rings(bm_sl, sl_pts, rot_mats=sl_mats)
            sl_obj = _create_mesh_object(f"{name}_sleeve_{side}", bm_sl, col, shirt_mat, smooth=True)
            _bind_to_armature(sl_obj, arm_obj, f"upper_arm.{side}", outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat)

            bm_arm = bmesh.new()
            r_skin = 0.054 * chub
            arm_pts = [
                (p_sh.lerp(p_el, 0.72), r_skin * 0.95, r_skin * 0.95, 18),
                (p_el, r_skin * 0.98, r_skin * 0.98, 18),
                (p_el.lerp(p_wr, 0.5), r_skin * 0.94, r_skin * 0.94, 18),
                (p_wr, r_skin * 0.84, r_skin * 0.84, 18),
            ]
            arm_mats = [
                _z_align_mat(arm_dir1),
                _z_align_mat(arm_dir_mid),
                _z_align_mat(arm_dir2),
                _z_align_mat(arm_dir2),
            ]
            _loft_rings(bm_arm, arm_pts, rot_mats=arm_mats)
            arm_weights = {f"upper_arm.{side}": [], f"forearm.{side}": []}
            el_plane_n = arm_dir_mid
            for v in bm_arm.verts:
                d_el = (v.co - p_el).dot(el_plane_n)
                u = max(0.0, min(1.0, (d_el + 0.035) / 0.070))
                arm_weights[f"upper_arm.{side}"].append((v.index, 1.0 - u))
                arm_weights[f"forearm.{side}"].append((v.index, u))
            arm_mesh_obj = _create_mesh_object(f"{name}_arm_{side}", bm_arm, col, skin_mat, smooth=True)
            _bind_to_armature(arm_mesh_obj, arm_obj, arm_weights, outline_thickness=outline_thickness * 0.78, outline_mat=outline_mat)
        else:
            bm_arm = bmesh.new()
            arm_pts = [
                (p_sh - arm_dir1 * 0.015, r_arm * 0.72, r_arm * 0.72, 18),
                (p_sh + arm_dir1 * 0.025, r_arm * 1.02, r_arm * 1.02, 18),
                (p_sh.lerp(p_el, 0.5), r_arm, r_arm, 18),
                (p_el, r_arm * 0.96, r_arm * 0.96, 18),
                (p_el.lerp(p_wr, 0.5), r_arm * 0.92, r_arm * 0.92, 18),
                (p_wr + arm_dir2 * -0.015, r_arm * 1.04, r_arm * 1.04, 18),
                (p_wr, r_arm * 0.72, r_arm * 0.72, 18),
            ]
            arm_mats = [
                _z_align_mat(arm_dir1),
                _z_align_mat(arm_dir1),
                _z_align_mat(arm_dir1),
                _z_align_mat(arm_dir_mid),
                _z_align_mat(arm_dir2),
                _z_align_mat(arm_dir2),
                _z_align_mat(arm_dir2),
            ]
            _loft_rings(bm_arm, arm_pts, rot_mats=arm_mats)

            arm_weights = {f"upper_arm.{side}": [], f"forearm.{side}": []}
            el_plane_n = arm_dir_mid
            for v in bm_arm.verts:
                d_el = (v.co - p_el).dot(el_plane_n)
                u = max(0.0, min(1.0, (d_el + 0.045) / 0.090))
                arm_weights[f"upper_arm.{side}"].append((v.index, 1.0 - u))
                arm_weights[f"forearm.{side}"].append((v.index, u))

            arm_mesh_obj = _create_mesh_object(f"{name}_arm_{side}", bm_arm, col, sleeve_mat, smooth=True)
            _bind_to_armature(arm_mesh_obj, arm_obj, arm_weights, outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat)

        # Rounded stylized mitten hand + thumb
        hand_center = p_wr.lerp(p_hd, 0.52)
        hand_rot = _z_align_mat((p_hd - p_wr).normalized())
        bm_hand = _make_quad_sphere_bmesh((0.056 * chub, 0.064 * chub, 0.068 * chub), cuts=3)
        bmesh.ops.rotate(bm_hand, verts=bm_hand.verts, matrix=hand_rot)
        bmesh.ops.translate(bm_hand, verts=bm_hand.verts, vec=hand_center)

        bm_thumb = _make_quad_sphere_bmesh((0.028 * chub, 0.032 * chub, 0.036 * chub), cuts=2)
        bmesh.ops.rotate(bm_thumb, verts=bm_thumb.verts, matrix=hand_rot)
        bmesh.ops.translate(bm_thumb, verts=bm_thumb.verts, vec=hand_center + Vector((-sx * 0.036, -0.040, 0.014)))

        # Merge palm + thumb cleanly
        vmap = {v: bm_hand.verts.new(v.co) for v in bm_thumb.verts}
        for f in bm_thumb.faces:
            bm_hand.faces.new([vmap[v] for v in f.verts])
        bm_thumb.free()
        bmesh.ops.recalc_face_normals(bm_hand, faces=bm_hand.faces)

        hand_obj = _create_mesh_object(f"{name}_hand_{side}", bm_hand, col, glove_mat, smooth=True)
        _bind_to_armature(hand_obj, arm_obj, f"hand.{side}", outline_thickness=outline_thickness * 0.78, outline_mat=outline_mat)

    # 6. Short Thick Legs + Chunky Rounded Boots (Sole cleanly at Z = 0.0)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        lx = sx * hip_x
        bm_leg = bmesh.new()
        _loft_rings(
            bm_leg,
            [
                (Vector((lx, 0.0, ankle_z - 0.01)), 0.078 * chub, 0.078 * chub, 18),
                (Vector((lx, 0.0, ankle_z + 0.025)), 0.084 * chub, 0.084 * chub, 18),
                (Vector((lx, 0.0, (hip_z + ankle_z) * 0.5)), 0.082 * chub, 0.082 * chub, 18),
                (Vector((lx, 0.0, hip_z + 0.02)), 0.094 * chub, 0.092 * chub, 18),
            ],
        )
        knee_z = (hip_z + ankle_z) * 0.5
        leg_weights = {f"thigh.{side}": [], f"shin.{side}": []}
        for v in bm_leg.verts:
            u = max(0.0, min(1.0, (v.co.z - (knee_z - 0.05)) / 0.10))
            leg_weights[f"shin.{side}"].append((v.index, 1.0 - u))
            leg_weights[f"thigh.{side}"].append((v.index, u))

        leg_obj = _create_mesh_object(f"{name}_leg_{side}", bm_leg, col, pants_mat, smooth=True)
        _bind_to_armature(leg_obj, arm_obj, leg_weights, outline_thickness=outline_thickness * 0.85, outline_mat=outline_mat)

        # Boot Upper (chunky rounded boot & toe box seated cleanly into sole)
        bm_boot = _make_quad_sphere_bmesh((0.086 * chub, 0.125 * chub, 0.068), cuts=3)
        for v in bm_boot.verts:
            if v.co.z < -0.032:
                v.co.z = -0.032
            if v.co.y < 0.0:
                v.co.y *= 1.15
                v.co.x *= 1.05
            v.co.y -= 0.038
            v.co.x += lx
            v.co.z += 0.064
        bmesh.ops.recalc_face_normals(bm_boot, faces=bm_boot.faces)
        boot_obj = _create_mesh_object(f"{name}_boot_{side}", bm_boot, col, shoes_mat, smooth=True)
        _bind_to_armature(boot_obj, arm_obj, f"foot.{side}", outline_thickness=outline_thickness * 0.80, outline_mat=outline_mat)

        # Thick Boot Sole resting strictly at Z = 0.0
        bm_sole = _make_quad_sphere_bmesh((0.092 * chub, 0.136 * chub, 0.026), cuts=3)
        for v in bm_sole.verts:
            if v.co.y < 0.0:
                v.co.y *= 1.14
            v.co.z = 0.0 if v.co.z < 0.0 else 0.038
            v.co.y -= 0.040
            v.co.x += lx
        bmesh.ops.recalc_face_normals(bm_sole, faces=bm_sole.faces)
        sole_obj = _create_mesh_object(f"{name}_sole_{side}", bm_sole, col, sole_mat, smooth=True)
        _bind_to_armature(sole_obj, arm_obj, f"foot.{side}", outline_thickness=outline_thickness * 0.65, outline_mat=outline_mat)

    rig = {
        "name": name,
        "config": cfg,
        "collection": col,
        "root": arm_obj,
        "armature": arm_obj,
        "head_mesh": head_obj,
        "face": face_dict,
        "base_position": tuple(position),
    }
    set_face(rig, eyes="open", mouth="smile")
    apply_preset(rig, "idle")
    return rig


def set_face(
    rig: dict,
    eyes: str = "open",
    mouth: str = "smile",
    brow_lift: float = 0.0,
    brow_angry: float | None = None,
) -> None:
    """Switch face expression via Armature driver properties (no manual per-mesh keyframing)."""
    arm_obj = rig["armature"]
    e_norm = EYE_ALIASES.get(eyes, eyes)
    m_norm = MOUTH_ALIASES.get(mouth, mouth)
    if e_norm not in EYE_STATE_INDEX:
        raise ValueError(f"Unknown eyes={eyes!r}; expected one of {EYE_STATES}")
    if m_norm not in MOUTH_STATE_INDEX:
        raise ValueError(f"Unknown mouth={mouth!r}; expected one of {MOUTH_STATES}")

    arm_obj["eye_state"] = EYE_STATE_INDEX[e_norm]
    arm_obj["mouth_state"] = MOUTH_STATE_INDEX[m_norm]
    arm_obj["brow_lift"] = max(0.0, min(1.0, float(brow_lift)))
    if brow_angry is None:
        arm_obj["brow_angry"] = 1.0 if e_norm == "angry" else 0.0
    else:
        arm_obj["brow_angry"] = max(0.0, min(1.0, float(brow_angry)))
    arm_obj.update_tag()


def keyframe_face(
    rig: dict,
    eyes: str,
    mouth: str,
    frame: int | float,
    brow_lift: float = 0.0,
    brow_angry: float | None = None,
) -> int:
    """Keyframe Armature face driver properties cleanly with CONSTANT discrete switches."""
    f = max(1, round(frame))
    set_face(rig, eyes=eyes, mouth=mouth, brow_lift=brow_lift, brow_angry=brow_angry)
    arm_obj = rig["armature"]
    for prop in ("eye_state", "mouth_state", "brow_lift", "brow_angry"):
        arm_obj.keyframe_insert(data_path=f'["{prop}"]', frame=f)

    for fc in _iter_fcurves(arm_obj):
        if fc.data_path in ('["eye_state"]', '["mouth_state"]'):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"
    return f


def _pose_bone(arm_obj: bpy.types.Object, bone_name: str, rot_deg=(0.0, 0.0, 0.0), scale=None, loc=None) -> None:
    pb = arm_obj.pose.bones.get(bone_name)
    if pb is None:
        return
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    if scale is not None:
        pb.scale = Vector(scale)
    if loc is not None:
        pb.location = Vector(loc)


def set_pose(
    rig: dict,
    arm_l: tuple[float, float, float] = (0.0, 0.0, 0.0),
    forearm_l: tuple[float, float, float] = (0.0, 0.0, 0.0),
    arm_r: tuple[float, float, float] = (0.0, 0.0, 0.0),
    forearm_r: tuple[float, float, float] = (0.0, 0.0, 0.0),
    spine_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    chest_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    head_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    thigh_l: tuple[float, float, float] = (0.0, 0.0, 0.0),
    shin_l: tuple[float, float, float] = (0.0, 0.0, 0.0),
    thigh_r: tuple[float, float, float] = (0.0, 0.0, 0.0),
    shin_r: tuple[float, float, float] = (0.0, 0.0, 0.0),
    squash: float = 1.0,
    bob_z: float = 0.0,
    turn_z: float | None = None,
) -> None:
    """Apply intuitive pose rotations (degrees) and volume-preserving squash/stretch.

    arm_l / arm_r: (forward_deg, out_up_deg, twist_deg) mirrored cleanly across L/R.
    forearm_l / forearm_r: (elbow_bend_deg, side_deg, twist_deg).
    spine_rot / chest_rot / head_rot: (pitch_fwd_deg, yaw_left_deg, roll_deg).
    """
    arm_obj = rig["armature"]
    inv_sq = 1.0 / math.sqrt(max(0.5, float(squash)))

    _pose_bone(arm_obj, "hips", rot_deg=(0.0, 0.0, 0.0), scale=(inv_sq, inv_sq, squash), loc=(0.0, 0.0, bob_z))
    _pose_bone(arm_obj, "spine", rot_deg=spine_rot)
    _pose_bone(arm_obj, "chest", rot_deg=chest_rot)
    _pose_bone(arm_obj, "neck", rot_deg=(head_rot[0] * 0.35, head_rot[1] * 0.35, head_rot[2] * 0.35))
    _pose_bone(arm_obj, "head", rot_deg=(head_rot[0] * 0.65, head_rot[1] * 0.65, head_rot[2] * 0.65))

    # With bone roll aligned (+Y along limb, +Z back, +X left):
    # -rot_x = swing forward (-Y_world); -rot_z = abduct L (+X_world out/up); -rot_y = outward twist
    _pose_bone(arm_obj, "upper_arm.L", rot_deg=(-arm_l[0], -arm_l[2], -arm_l[1]))
    _pose_bone(arm_obj, "forearm.L", rot_deg=(-forearm_l[0], -forearm_l[2], -forearm_l[1]))
    _pose_bone(arm_obj, "upper_arm.R", rot_deg=(-arm_r[0], arm_r[2], arm_r[1]))
    _pose_bone(arm_obj, "forearm.R", rot_deg=(-forearm_r[0], forearm_r[2], forearm_r[1]))

    _pose_bone(arm_obj, "thigh.L", rot_deg=(-thigh_l[0], -thigh_l[2], -thigh_l[1]))
    _pose_bone(arm_obj, "shin.L", rot_deg=(shin_l[0], -shin_l[2], -shin_l[1]))
    _pose_bone(arm_obj, "thigh.R", rot_deg=(-thigh_r[0], thigh_r[2], thigh_r[1]))
    _pose_bone(arm_obj, "shin.R", rot_deg=(shin_r[0], shin_r[2], shin_r[1]))

    if turn_z is not None:
        arm_obj.rotation_euler = Euler((0.0, 0.0, math.radians(turn_z)), "XYZ")


POSE_PRESETS = {
    "idle": {
        "arm_l": (6.0, 4.0, 0.0),
        "forearm_l": (16.0, 0.0, 4.0),
        "arm_r": (5.0, 4.0, 0.0),
        "forearm_r": (14.0, 0.0, 4.0),
        "spine_rot": (2.0, 2.0, 0.0),
        "chest_rot": (1.0, 2.0, 0.0),
        "head_rot": (-2.0, -3.0, 3.0),
        "squash": 1.0,
    },
    "wave": {
        "arm_l": (12.0, 88.0, -10.0),
        "forearm_l": (24.0, 68.0, 0.0),
        "arm_r": (8.0, 6.0, 0.0),
        "forearm_r": (18.0, 0.0, 4.0),
        "spine_rot": (-3.0, 6.0, -5.0),
        "head_rot": (-4.0, 8.0, -6.0),
        "squash": 1.03,
    },
    "point": {
        "arm_l": (8.0, 6.0, 0.0),
        "forearm_l": (20.0, 0.0, 4.0),
        "arm_r": (34.0, 74.0, -14.0),
        "forearm_r": (10.0, 0.0, 0.0),
        "spine_rot": (5.0, -12.0, 0.0),
        "head_rot": (2.0, -10.0, 4.0),
        "squash": 1.0,
    },
    "point_l": {
        "arm_l": (34.0, 74.0, -14.0),
        "forearm_l": (10.0, 0.0, 0.0),
        "arm_r": (8.0, 6.0, 0.0),
        "forearm_r": (20.0, 0.0, 4.0),
        "spine_rot": (5.0, 12.0, 0.0),
        "head_rot": (2.0, 10.0, -4.0),
        "squash": 1.0,
    },
    "shrug": {
        "arm_l": (20.0, 42.0, -28.0),
        "forearm_l": (74.0, 18.0, -18.0),
        "arm_r": (20.0, 42.0, -28.0),
        "forearm_r": (74.0, 18.0, -18.0),
        "spine_rot": (-4.0, 0.0, 3.0),
        "head_rot": (-4.0, -5.0, 10.0),
        "squash": 0.94,
    },
    "arms_up": {
        "arm_l": (22.0, 126.0, -12.0),
        "forearm_l": (20.0, 10.0, 0.0),
        "arm_r": (22.0, 126.0, -12.0),
        "forearm_r": (20.0, 10.0, 0.0),
        "spine_rot": (-8.0, 0.0, 0.0),
        "head_rot": (-10.0, 0.0, 0.0),
        "squash": 1.07,
    },
    "hand_on_chest": {
        "arm_l": (6.0, 4.0, 0.0),
        "forearm_l": (18.0, 0.0, 4.0),
        "arm_r": (38.0, -12.0, 28.0),
        "forearm_r": (84.0, -42.0, 16.0),
        "spine_rot": (4.0, 4.0, 3.0),
        "head_rot": (5.0, 4.0, 6.0),
        "squash": 0.98,
    },
    "nod": {
        "arm_l": (8.0, 4.0, 0.0),
        "forearm_l": (20.0, 0.0, 4.0),
        "arm_r": (8.0, 4.0, 0.0),
        "forearm_r": (20.0, 0.0, 4.0),
        "spine_rot": (5.0, 0.0, 0.0),
        "head_rot": (18.0, 0.0, 0.0),
        "squash": 0.97,
    },
    "swing": {
        "arm_l": (118.0, 22.0, 0.0),
        "forearm_l": (24.0, 10.0, 0.0),
        "arm_r": (42.0, 12.0, 0.0),
        "forearm_r": (52.0, 16.0, 0.0),
        "spine_rot": (-10.0, 12.0, 0.0),
        "head_rot": (-8.0, 6.0, 0.0),
        "squash": 1.04,
    },
}


def get_walk_pose(phase_rad: float) -> dict:
    """Return a clean procedural walk-cycle pose dict for a phase in [0, 2*pi)."""
    s = math.sin(phase_rad)
    c = math.cos(phase_rad)
    bob = abs(s) * 0.028 - 0.010
    squash = 1.0 + 0.035 * math.cos(2.0 * phase_rad)
    return {
        "arm_l": (-s * 34.0 + 6.0, 6.0, 0.0),
        "forearm_l": (22.0 + max(0.0, -s) * 18.0, 0.0, 4.0),
        "arm_r": (s * 34.0 + 6.0, 6.0, 0.0),
        "forearm_r": (22.0 + max(0.0, s) * 18.0, 0.0, 4.0),
        "thigh_l": (s * 30.0, 0.0, 0.0),
        "shin_l": (max(0.0, -c) * 32.0 + 6.0, 0.0, 0.0),
        "thigh_r": (-s * 30.0, 0.0, 0.0),
        "shin_r": (max(0.0, c) * 32.0 + 6.0, 0.0, 0.0),
        "spine_rot": (4.0, -s * 6.0, c * 2.5),
        "chest_rot": (2.0, -s * 5.0, -c * 2.0),
        "head_rot": (-2.0, s * 6.0, -c * 1.5),
        "bob_z": bob,
        "squash": squash,
    }


def get_idle_pose(phase_rad: float) -> dict:
    """Return a subtle breathing/sway idle-cycle pose dict for a phase in [0, 2*pi)."""
    s = math.sin(phase_rad)
    c = math.cos(phase_rad)
    return {
        "arm_l": (6.0 + s * 2.5, 4.0 + c * 2.0, 0.0),
        "forearm_l": (16.0 + s * 3.0, 0.0, 4.0),
        "arm_r": (5.0 - s * 2.5, 4.0 + c * 2.0, 0.0),
        "forearm_r": (14.0 - s * 3.0, 0.0, 4.0),
        "spine_rot": (2.0 + s * 1.8, 2.0 + c * 1.5, 0.0),
        "chest_rot": (1.0 + s * 1.5, 2.0, 0.0),
        "head_rot": (-2.0 - s * 2.0, -3.0 + c * 2.5, 3.0),
        "bob_z": s * 0.008,
        "squash": 1.0 - s * 0.012,
    }


def apply_preset(rig: dict, preset: str, frame: int | None = None) -> None:
    """Apply a named gesture/pose preset from POSE_PRESETS."""
    if preset not in POSE_PRESETS:
        raise ValueError(f"Unknown preset={preset!r}; expected one of {tuple(POSE_PRESETS)}")
    params = POSE_PRESETS[preset]
    if frame is not None:
        keyframe_pose(rig, frame, **params)
    else:
        set_pose(rig, **params)


def keyframe_pose(rig: dict, frame: int | float, **pose_kwargs) -> int:
    """Apply pose and keyframe all relevant Armature bones at an integer frame."""
    f = max(1, round(frame))
    if pose_kwargs:
        set_pose(rig, **pose_kwargs)
    arm_obj = rig["armature"]
    arm_obj.keyframe_insert(data_path="rotation_euler", frame=f)
    arm_obj.keyframe_insert(data_path="location", frame=f)
    for pb in arm_obj.pose.bones:
        pb.keyframe_insert(data_path="rotation_euler", frame=f)
        if pb.name in ("hips", "spine", "head"):
            pb.keyframe_insert(data_path="scale", frame=f)
            if pb.name == "hips":
                pb.keyframe_insert(data_path="location", frame=f)
    return f


def _setup_neutral_studio(scene: bpy.types.Scene) -> None:
    """Configure neutral studio lighting and smooth gradient cyclorama for Deliverable A."""
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("NeutralStudioWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = parse_color("#DFE6EE")
    bg.inputs["Strength"].default_value = 0.45
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    col = _ensure_collection("StudioSet")

    # Neutral matte floor disc
    floor_mat = make_toon_material("StudioFloorMat", "#E5EAF0", shadow_tint=(0.72, 0.75, 0.84), rim_strength=0.0)
    bm_fl = bmesh.new()
    bmesh.ops.create_cone(bm_fl, cap_ends=True, cap_tris=False, segments=64, radius1=12.0, radius2=12.0, depth=0.1)
    bmesh.ops.translate(bm_fl, verts=bm_fl.verts, vec=(0.0, 0.0, -0.05))
    _create_mesh_object("StudioFloor", bm_fl, col, floor_mat, smooth=True)

    # Neutral soft cyclorama backdrop wall
    wall_mat = make_toon_material("StudioBackdropMat", "#D8E0EA", flat_unlit=True)
    bm_bg = bmesh.new()
    bmesh.ops.create_grid(bm_bg, x_segments=1, y_segments=1, size=14.0)
    bmesh.ops.rotate(bm_bg, verts=bm_bg.verts, matrix=Euler((math.radians(90.0), 0.0, 0.0)).to_matrix())
    bmesh.ops.translate(bm_bg, verts=bm_bg.verts, vec=(0.0, 3.8, 3.0))
    _create_mesh_object("StudioBackdrop", bm_bg, col, wall_mat, smooth=False, cast_shadow=False)

    # Key light (3/4 front-right warm-neutral sun for clean 3-band toon steps)
    sun_data = bpy.data.lights.new("StudioKeySun", type="SUN")
    sun_data.energy = 2.8
    sun_data.color = parse_color("#FFF7EA")[:3]
    sun_data.angle = math.radians(3.5)
    sun = bpy.data.objects.new("StudioKeySun", sun_data)
    sun.location = (4.0, -4.0, 6.0)
    sun.rotation_euler = (math.radians(48.0), math.radians(10.0), math.radians(-34.0))
    col.objects.link(sun)

    # Soft cool-neutral fill from left so shadow band stays readable
    fill_data = bpy.data.lights.new("StudioFill", type="AREA")
    fill_data.energy = 28.0
    fill_data.size = 5.5
    fill_data.color = parse_color("#D8E7FA")[:3]
    fill = bpy.data.objects.new("StudioFill", fill_data)
    fill.location = (-3.6, -4.0, 2.4)
    fill_dir = Vector((0.0, 0.0, 0.9)) - fill.location
    fill.rotation_euler = fill_dir.to_track_quat("-Z", "Y").to_euler()
    col.objects.link(fill)

    # Subtle back rim light
    rim_data = bpy.data.lights.new("StudioRim", type="AREA")
    rim_data.energy = 32.0
    rim_data.size = 4.5
    rim_data.color = parse_color("#FFF5DF")[:3]
    rim = bpy.data.objects.new("StudioRim", rim_data)
    rim.location = (-1.2, 3.6, 2.8)
    rim_dir = Vector((0.0, 0.0, 1.0)) - rim.location
    rim.rotation_euler = rim_dir.to_track_quat("-Z", "Y").to_euler()
    col.objects.link(rim)


def render_step_a_tiles_inside_blender(
    tmp_dir: str | Path,
    character_config: str | Path = "characters/boy.json",
    engine: str = "BLENDER_EEVEE",
    samples: int = 24,
) -> dict:
    """Inside Blender: render Front + 3/4 views and all 5 eye & 6 mouth state tiles."""
    tmp_path = Path(tmp_dir).resolve()
    tmp_path.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = engine
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples

    _setup_neutral_studio(scene)

    # 1. Front View & 3/4 View side-by-side on neutral studio backdrop
    rig_front = make_character(
        character_config,
        position=(-0.56, 0.0, 0.0),
        overrides={"name": "Char_Front"},
    )
    set_face(rig_front, eyes="open", mouth="smile")
    apply_preset(rig_front, "idle")

    rig_three_quarter = make_character(
        character_config,
        position=(0.64, 0.0, 0.0),
        overrides={"name": "Char_34"},
    )
    set_face(rig_three_quarter, eyes="open", mouth="smile")
    apply_preset(rig_three_quarter, "wave")
    rig_three_quarter["armature"].rotation_euler = Euler((0.0, 0.0, math.radians(-34.0)), "XYZ")

    cam_data = bpy.data.cameras.new("ViewsCamera")
    cam_data.lens = 42.0
    cam_obj = bpy.data.objects.new("ViewsCamera", cam_data)
    cam_obj.location = (0.0, -4.15, 0.96)
    cam_dir = Vector((0.0, 0.0, 0.86)) - cam_obj.location
    cam_obj.rotation_euler = cam_dir.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    views_png = tmp_path / "views_front_34.png"
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 920
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(views_png)
    bpy.ops.render.render(write_still=True)

    # 2. Close-up Contact Sheet of all 5 eye states & 6 mouth states (move Char_34 far off-stage)
    rig_three_quarter["armature"].location = (60.0, 0.0, 0.0)
    rig_front["armature"].location = (0.0, 0.0, 0.0)
    rig_front["armature"].rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    apply_preset(rig_front, "idle")
    bpy.context.view_layer.update()

    head_cam_data = bpy.data.cameras.new("FaceSheetCamera")
    head_cam_data.lens = 68.0
    head_cam = bpy.data.objects.new("FaceSheetCamera", head_cam_data)
    head_cam.location = (0.0, -1.78, 1.24)
    h_dir = Vector((0.0, -0.15, 1.22)) - head_cam.location
    head_cam.rotation_euler = h_dir.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(head_cam)
    scene.camera = head_cam

    scene.render.resolution_x = 340
    scene.render.resolution_y = 340

    eye_cells: list[dict] = []
    for idx, e_name in enumerate(EYE_STATES):
        brow_lift = 0.85 if e_name == "wide" else 0.0
        brow_angry = 1.0 if e_name == "angry" else 0.0
        set_face(rig_front, eyes=e_name, mouth="closed", brow_lift=brow_lift, brow_angry=brow_angry)
        bpy.context.view_layer.update()
        cell_path = tmp_path / f"eye_{idx}.png"
        scene.render.filepath = str(cell_path)
        bpy.ops.render.render(write_still=True)
        eye_cells.append({"label": f"EYE: {e_name}", "path": str(cell_path)})

    mouth_cells: list[dict] = []
    for idx, m_name in enumerate(MOUTH_STATES):
        set_face(rig_front, eyes="open", mouth=m_name, brow_lift=0.0, brow_angry=0.0)
        bpy.context.view_layer.update()
        cell_path = tmp_path / f"mouth_{idx}.png"
        scene.render.filepath = str(cell_path)
        bpy.ops.render.render(write_still=True)
        mouth_cells.append({"label": f"MOUTH: {m_name}", "path": str(cell_path)})

    manifest = {
        "views_png": str(views_png),
        "eye_cells": eye_cells,
        "mouth_cells": mouth_cells,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def assemble_step_a_sheet(manifest: dict, output_path: str | Path) -> Path:
    """Assemble Front + 3/4 views and labeled 5-eye / 6-mouth contact sheet using Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    sheet_w = 1920
    views_img = Image.open(manifest["views_png"]).convert("RGB")
    views_scaled_h = round(views_img.height * (sheet_w / views_img.width))
    views_img = views_img.resize((sheet_w, views_scaled_h), Image.Resampling.LANCZOS)

    pad = 24
    label_h = 38
    row_hdr_h = 46
    cell_sz_eye = 320
    cell_sz_mouth = 285

    eyes_row_h = row_hdr_h + cell_sz_eye + label_h + pad
    mouth_row_h = row_hdr_h + cell_sz_mouth + label_h + pad
    sheet_h = views_scaled_h + eyes_row_h + mouth_row_h + 24

    sheet = Image.new("RGB", (sheet_w, sheet_h), (222, 229, 238))
    sheet.paste(views_img, (0, 0))
    draw = ImageDraw.Draw(sheet)

    try:
        font_hdr = ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 26)
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 22)
    except Exception:
        font_hdr = ImageFont.load_default()
        font_lbl = ImageFont.load_default()

    for label, cx in (("FRONT VIEW (40% Head, Toon + Outline)", 480), ("3/4 VIEW (Pose + Face Layer Fit)", 1440)):
        tw = draw.textlength(label, font=font_hdr)
        draw.rounded_rectangle([cx - tw * 0.5 - 18, 22, cx + tw * 0.5 + 18, 66], radius=10, fill=(32, 36, 46))
        draw.text((cx - tw * 0.5, 29), label, fill=(255, 255, 255), font=font_hdr)

    eye_cells = manifest["eye_cells"]
    y_eye_top = views_scaled_h + 10
    draw.text((36, y_eye_top + 6), "EYE STATES (Driver-Swapped + Brow Shape Keys)", fill=(32, 36, 46), font=font_hdr)
    total_eye_w = len(eye_cells) * cell_sz_eye + (len(eye_cells) - 1) * pad
    x0_eye = (sheet_w - total_eye_w) // 2
    y_eye_cells = y_eye_top + row_hdr_h
    for i, item in enumerate(eye_cells):
        cx = x0_eye + i * (cell_sz_eye + pad)
        cell = Image.open(item["path"]).convert("RGB").resize((cell_sz_eye, cell_sz_eye), Image.Resampling.LANCZOS)
        draw.rounded_rectangle([cx - 3, y_eye_cells - 3, cx + cell_sz_eye + 3, y_eye_cells + cell_sz_eye + label_h], radius=10, fill=(36, 41, 52))
        sheet.paste(cell, (cx, y_eye_cells))
        tw = draw.textlength(item["label"], font=font_lbl)
        draw.text((cx + (cell_sz_eye - tw) * 0.5, y_eye_cells + cell_sz_eye + 6), item["label"], fill=(255, 255, 255), font=font_lbl)

    mouth_cells = manifest["mouth_cells"]
    y_m_top = y_eye_top + eyes_row_h
    draw.text((36, y_m_top + 6), "MOUTH SHAPES (Driver-Swapped Procedural Decal Library)", fill=(32, 36, 46), font=font_hdr)
    total_m_w = len(mouth_cells) * cell_sz_mouth + (len(mouth_cells) - 1) * 18
    x0_m = (sheet_w - total_m_w) // 2
    y_m_cells = y_m_top + row_hdr_h
    for i, item in enumerate(mouth_cells):
        cx = x0_m + i * (cell_sz_mouth + 18)
        cell = Image.open(item["path"]).convert("RGB").resize((cell_sz_mouth, cell_sz_mouth), Image.Resampling.LANCZOS)
        draw.rounded_rectangle([cx - 3, y_m_cells - 3, cx + cell_sz_mouth + 3, y_m_cells + cell_sz_mouth + label_h], radius=10, fill=(36, 41, 52))
        sheet.paste(cell, (cx, y_m_cells))
        tw = draw.textlength(item["label"], font=font_lbl)
        draw.text((cx + (cell_sz_mouth - tw) * 0.5, y_m_cells + cell_sz_mouth + 6), item["label"], fill=(255, 255, 255), font=font_lbl)

    sheet.save(out_file)
    return out_file


def render_step_a_deliverable(
    output_path: str | Path = "out/deliverable_a.png",
    character_config: str | Path = "characters/boy.json",
    config_path: str | Path = "config.json",
    samples: int = 24,
) -> Path:
    """Host-Python entrypoint: invoke headless Blender for Step A tiles, then assemble sheet."""
    import subprocess

    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out_file = Path(output_path).resolve()
    tmp_dir = Path(_PROJECT_ROOT) / "build" / "step_a_tmp"

    cmd = [
        cfg["blender_path"],
        "--factory-startup",
        "-b",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        "--inside-blender-step-a",
        "--tmp-dir",
        str(tmp_dir),
        "--char-config",
        str(character_config),
        "--engine",
        cfg.get("engine", "BLENDER_EEVEE"),
        "--samples",
        str(samples),
    ]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender Step A render failed with exit code {proc.returncode}")

    manifest = json.loads((tmp_dir / "manifest.json").read_text(encoding="utf-8"))
    return assemble_step_a_sheet(manifest, out_file)


def _parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        sub_argv = argv[argv.index("--") + 1 :]
    else:
        sub_argv = argv[1:]
    parser = argparse.ArgumentParser(description="Stylized character generator.")
    parser.add_argument("--inside-blender-step-a", action="store_true")
    parser.add_argument("--tmp-dir", type=str, default="build/step_a_tmp")
    parser.add_argument("--char-config", type=str, default="characters/boy.json")
    parser.add_argument("--engine", type=str, default="BLENDER_EEVEE")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--step-a", type=str, default="", help="Render and assemble Deliverable A PNG.")
    return parser.parse_args(sub_argv)


if __name__ == "__main__":
    args = _parse_cli_args()
    if args.inside_blender_step_a:
        res = render_step_a_tiles_inside_blender(
            args.tmp_dir,
            character_config=args.char_config,
            engine=args.engine,
            samples=args.samples,
        )
        print("STEP_A_TILES_DONE:", len(res["eye_cells"]), len(res["mouth_cells"]))
    elif args.step_a:
        out = render_step_a_deliverable(args.step_a, character_config=args.char_config, samples=args.samples)
        print("STEP_A_SHEET:", out)
