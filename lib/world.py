"""Procedural & CC0-manifest 3D stage builder and named anchor registry for Blender (bpy).

Provides a clean outdoor stylized toon environment ('stage') with golden-hour lighting,
sky gradient or cached HDRI, optional atmospheric horizon mist, manifest-driven CC0 prop
placement via lib/asset_fetcher.py, and named anchor empties accessible via get_anchor().
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from lib.asset_fetcher import (
    import_mesh_prop,
    import_polyhaven_blend_asset,
    resolve_scene_manifest,
)
from lib.toon import (
    make_toon_material,
    make_toon_texture_material,
    parse_color,
)


ANCHOR_COLLECTION_NAME = "Anchors"
SET_COLLECTION_NAME = "WorldSet"


def _ensure_collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def _link_bmesh(
    name: str,
    bm: bmesh.types.BMesh,
    collection: bpy.types.Collection,
    material: bpy.types.Material | None = None,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    smooth: bool = False,
    cast_shadow: bool = True,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    if smooth:
        for f in bm.faces:
            f.smooth = True
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.rotation_mode = "XYZ"
    obj.location = location
    obj.rotation_euler = rotation
    obj.scale = scale
    obj.visible_shadow = cast_shadow
    if material is not None:
        mesh.materials.append(material)
    collection.objects.link(obj)
    return obj


def _make_box(
    name: str,
    size: tuple[float, float, float],
    collection: bpy.types.Collection,
    material: bpy.types.Material,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    cast_shadow: bool = True,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size
    bmesh.ops.scale(bm, verts=bm.verts, vec=(sx, sy, sz))
    return _link_bmesh(
        name,
        bm,
        collection,
        material=material,
        location=location,
        rotation=rotation,
        smooth=False,
        cast_shadow=cast_shadow,
    )


def _make_cylinder(
    name: str,
    radius1: float,
    radius2: float,
    depth: float,
    segments: int,
    collection: bpy.types.Collection,
    material: bpy.types.Material,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    smooth: bool = False,
    cast_shadow: bool = True,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    return _link_bmesh(
        name,
        bm,
        collection,
        material=material,
        location=location,
        rotation=rotation,
        smooth=smooth,
        cast_shadow=cast_shadow,
    )


def _make_icosphere(
    name: str,
    radius: float,
    subdivisions: int,
    collection: bpy.types.Collection,
    material: bpy.types.Material,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
    return _link_bmesh(
        name,
        bm,
        collection,
        material=material,
        location=location,
        scale=scale,
        smooth=False,
        cast_shadow=True,
    )


def _create_anchor(
    name: str,
    location: tuple[float, float, float],
    anchor_type: str = "spot",
) -> bpy.types.Object:
    col = _ensure_collection(ANCHOR_COLLECTION_NAME)
    anchor = bpy.data.objects.new(name, None)
    anchor.empty_display_type = "SPHERE" if anchor_type == "camera" else "PLAIN_AXES"
    anchor.empty_display_size = 0.28
    anchor.location = location
    anchor["anchor_type"] = anchor_type
    col.objects.link(anchor)
    return anchor


def get_anchor(name: str) -> bpy.types.Object:
    """Return a named anchor Empty created by build_set()."""
    col = bpy.data.collections.get(ANCHOR_COLLECTION_NAME)
    if col is not None:
        obj = col.objects.get(name)
        if obj is not None:
            return obj
    obj = bpy.data.objects.get(name)
    if obj is not None:
        return obj
    raise KeyError(f"Anchor {name!r} not found. Available anchors: {list_anchors()}")


def list_anchors() -> list[str]:
    col = bpy.data.collections.get(ANCHOR_COLLECTION_NAME)
    if col is None:
        return []
    return sorted(obj.name for obj in col.objects)


def _setup_golden_hour_sky(
    scene: bpy.types.Scene,
    mist: bool = True,
    hdri_path: str | Path | None = None,
) -> None:
    """Configure golden-hour sky gradient (or cached HDRI) and 3-point stylized lighting."""
    world = scene.world or bpy.data.worlds.new("GoldenHourWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True

    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (640, 0)

    if hdri_path and Path(hdri_path).is_file():
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-720, 0)

        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.location = (-500, 0)
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(-115.0))
        nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])

        env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
        env_tex.location = (-260, 0)
        env_tex.image = bpy.data.images.load(str(hdri_path), check_existing=True)
        nt.links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])

        bg_cam = nt.nodes.new("ShaderNodeBackground")
        bg_cam.location = (60, 90)
        bg_cam.inputs["Strength"].default_value = 0.85
        nt.links.new(env_tex.outputs["Color"], bg_cam.inputs["Color"])

        bg_amb = nt.nodes.new("ShaderNodeBackground")
        bg_amb.location = (60, -90)
        bg_amb.inputs["Strength"].default_value = 0.24
        nt.links.new(env_tex.outputs["Color"], bg_amb.inputs["Color"])

        lp = nt.nodes.new("ShaderNodeLightPath")
        lp.location = (60, 260)

        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (360, 0)
        nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
        nt.links.new(bg_amb.outputs["Background"], mix.inputs[1])
        nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    else:
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.location = (300, 0)
        bg.inputs["Strength"].default_value = 0.72

        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        tex_coord.location = (-560, 0)

        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep.location = (-340, 0)

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-60, 0)
        ramp.color_ramp.interpolation = "B_SPLINE"
        elts = ramp.color_ramp.elements
        elts[0].position = 0.0
        elts[0].color = parse_color("#F9B16E")
        elts[1].position = 0.55
        elts[1].color = parse_color("#4D79A8")

        mid = ramp.color_ramp.elements.new(0.16)
        mid.color = parse_color("#F6CFA1")

        upper = ramp.color_ramp.elements.new(0.32)
        upper.color = parse_color("#8AB0D2")

        nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    col = _ensure_collection(SET_COLLECTION_NAME)

    # Low golden-hour sun key light
    sun_data = bpy.data.lights.new("GoldenHourSun", type="SUN")
    sun_data.energy = 3.2
    sun_data.color = parse_color("#FFD39B")[:3]
    sun_data.angle = math.radians(2.8)
    sun = bpy.data.objects.new("GoldenHourSun", sun_data)
    sun.location = (6.0, 4.0, 5.0)
    sun.rotation_euler = (math.radians(62.0), math.radians(14.0), math.radians(135.0))
    col.objects.link(sun)

    # Cool sky fill from front-left
    fill_data = bpy.data.lights.new("SkyFill", type="AREA")
    fill_data.energy = 36.0
    fill_data.size = 7.0
    fill_data.color = parse_color("#C9E0FA")[:3]
    fill = bpy.data.objects.new("SkyFill", fill_data)
    fill.location = (-4.5, -5.5, 4.2)
    direction = Vector((0.0, 0.5, 0.8)) - fill.location
    fill.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    col.objects.link(fill)

    # Warm back-rim light
    rim_data = bpy.data.lights.new("GoldenRim", type="AREA")
    rim_data.energy = 42.0
    rim_data.size = 6.0
    rim_data.color = parse_color("#FFE4B0")[:3]
    rim = bpy.data.objects.new("GoldenRim", rim_data)
    rim.location = (0.0, 4.8, 3.2)
    rim_dir = Vector((0.0, 0.2, 1.0)) - rim.location
    rim.rotation_euler = rim_dir.to_track_quat("-Z", "Y").to_euler()
    col.objects.link(rim)

    if mist:
        mist_mat = bpy.data.materials.new("HorizonMistMat")
        if mist_mat.node_tree is None:
            mist_mat.use_nodes = True
        if hasattr(mist_mat, "surface_render_method"):
            mist_mat.surface_render_method = "BLENDED"
        mnt = mist_mat.node_tree
        mnt.nodes.clear()
        m_out = mnt.nodes.new("ShaderNodeOutputMaterial")
        m_mix = mnt.nodes.new("ShaderNodeMixShader")
        m_transp = mnt.nodes.new("ShaderNodeBsdfTransparent")
        m_emit = mnt.nodes.new("ShaderNodeEmission")
        m_emit.inputs["Color"].default_value = parse_color("#FFE1B8")
        m_emit.inputs["Strength"].default_value = 0.85

        m_tc = mnt.nodes.new("ShaderNodeTexCoord")
        m_sep = mnt.nodes.new("ShaderNodeSeparateXYZ")
        m_ramp = mnt.nodes.new("ShaderNodeValToRGB")
        m_ramp.color_ramp.interpolation = "EASE"
        m_ramp.color_ramp.elements[0].position = 0.0
        m_ramp.color_ramp.elements[0].color = (0.16, 0.16, 0.16, 1.0)
        m_ramp.color_ramp.elements[1].position = 0.95
        m_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)

        mnt.links.new(m_tc.outputs["Generated"], m_sep.inputs["Vector"])
        mnt.links.new(m_sep.outputs["Z"], m_ramp.inputs["Fac"])
        mnt.links.new(m_ramp.outputs["Color"], m_mix.inputs["Fac"])
        mnt.links.new(m_transp.outputs["BSDF"], m_mix.inputs[1])
        mnt.links.new(m_emit.outputs["Emission"], m_mix.inputs[2])
        mnt.links.new(m_mix.outputs["Shader"], m_out.inputs["Surface"])

        _make_box(
            "HorizonMistBand",
            (60.0, 0.05, 5.5),
            col,
            mist_mat,
            location=(0.0, 18.0, 1.8),
            cast_shadow=False,
        )


def _place_manifest_props(col: bpy.types.Collection, resolved: dict[str, dict]) -> None:
    """Optional generic prop placement when a scene_assets.json specifies placements."""
    for slot, info in resolved.items():
        if slot in ("hdri", "ground", "floor"):
            continue
        placements = info.get("placements") or []
        meshes = info.get("mesh_paths") or []
        primary = info.get("primary_file")
        for idx, pl in enumerate(placements):
            loc = tuple(pl.get("location", (0.0, 0.0, 0.0)))
            rot_z = float(pl.get("rotation_z_deg", 0.0))
            height = pl.get("target_height")
            max_dim = pl.get("target_max_dim")
            mesh_idx = int(pl.get("mesh_index", idx))
            if meshes:
                mpath = meshes[mesh_idx % len(meshes)]
                import_mesh_prop(
                    mpath,
                    col,
                    name_prefix=f"{slot}_{idx}",
                    location=loc,
                    target_height=height,
                    target_max_dim=max_dim,
                    rotation_z_deg=rot_z,
                    outline_thickness=float(pl.get("outline_thickness", 0.004)),
                )
            elif primary and str(primary).lower().endswith(".blend"):
                import_polyhaven_blend_asset(
                    primary,
                    col,
                    name_prefix=f"{slot}_{idx}",
                    location=loc,
                    target_height=height,
                    target_max_dim=max_dim,
                    rotation_z_deg=rot_z,
                    outline_thickness=float(pl.get("outline_thickness", 0.004)),
                )


def build_set(
    name: str = "stage",
    mist: bool = True,
    clear_scene: bool = True,
    assets_manifest: str | Path | None = None,
) -> dict[str, bpy.types.Object]:
    """Build a clean stylized toon stage (optionally enhanced via a scene_assets.json manifest)."""
    resolved: dict[str, dict] = {}
    if assets_manifest:
        resolved = resolve_scene_manifest(assets_manifest)

    if clear_scene:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"
    hdri_file = resolved.get("hdri", {}).get("primary_file")
    _setup_golden_hour_sky(scene, mist=mist, hdri_path=hdri_file)

    col = _ensure_collection(SET_COLLECTION_NAME)

    ground_files = resolved.get("ground", {}).get("files", {})
    if ground_files.get("color"):
        ground_mat = make_toon_texture_material(
            "StageGroundMat_ToonTex",
            color_map=ground_files["color"],
            normal_map=ground_files.get("normal"),
            normal_strength=0.16,
            uv_scale=(0.14, 0.14),
            coord_mode="Object",
            use_box_projection=True,
            tint="#93A65E",
            tint_mix=0.58,
            tint_blend_type="MIX",
            value_gain=1.35,
            saturation=0.75,
            shadow_tint=0.60,
            rim_strength=0.04,
        )
    else:
        ground_mat = make_toon_material("StageGroundMat", "#8EA362", shadow_tint=0.62, rim_strength=0.04)

    # Wide flat ground cylinder whose top face rests strictly at Z = 0.0
    _make_cylinder("StageGround", 68.0, 68.0, 0.4, 48, col, ground_mat, location=(0.0, 12.0, -0.20))

    # Distant low-poly horizon hills to frame any new story environment cleanly
    hill_mat = make_toon_material("DistantHillMat", "#7D93A8", rim_strength=0.12)
    hill_specs = [
        (-11.0, 24.0, 6.5, 3.2, 4.2),
        (-2.5, 27.0, 8.2, 3.5, 5.2),
        (7.5, 25.5, 7.4, 3.4, 4.6),
        (15.0, 23.0, 6.0, 3.0, 3.8),
    ]
    for idx, (hx, hy, sx_h, sy_h, sz_h) in enumerate(hill_specs):
        _make_icosphere(f"DistantHill_{idx}", 1.0, 1, col, hill_mat, location=(hx, hy, -0.4), scale=(sx_h, sy_h, sz_h))

    if resolved:
        _place_manifest_props(col, resolved)

    anchors = {
        "center_spot": _create_anchor("center_spot", (0.0, 0.35, 0.0), anchor_type="spot"),
        "platform_center": _create_anchor("platform_center", (0.0, 0.35, 0.0), anchor_type="spot"),
        "left_spot": _create_anchor("left_spot", (-0.85, 0.20, 0.0), anchor_type="spot"),
        "right_spot": _create_anchor("right_spot", (0.85, 0.20, 0.0), anchor_type="spot"),
        "bg_left": _create_anchor("bg_left", (-2.4, 2.8, 0.0), anchor_type="spot"),
        "bg_right": _create_anchor("bg_right", (2.4, 2.8, 0.0), anchor_type="spot"),
        "camera_start": _create_anchor("camera_start", (0.0, -4.85, 1.45), anchor_type="camera"),
        "camera_end": _create_anchor("camera_end", (0.0, -3.10, 1.25), anchor_type="camera"),
        "camera_focus": _create_anchor("camera_focus", (0.0, 0.45, 1.05), anchor_type="camera"),
    }
    return anchors


def render_phase2_test(
    output_path: str,
    set_name: str = "stage",
    engine: str = "BLENDER_EEVEE",
    samples: int = 24,
    assets_manifest: str | Path | None = None,
) -> list[str]:
    """Build the clean stage set and render an overview test image."""
    build_set(set_name, mist=True, clear_scene=True, assets_manifest=assets_manifest)

    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 1920
    scene.render.resolution_percentage = 100
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples

    col = _ensure_collection(SET_COLLECTION_NAME)
    cam_data = bpy.data.cameras.new("StageCamera")
    cam_data.lens = 30.0
    cam_obj = bpy.data.objects.new("StageCamera", cam_data)
    cam_obj.location = (0.0, -5.4, 1.75)
    direction = Vector((0.0, 0.5, 0.95)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    col.objects.link(cam_obj)
    scene.camera = cam_obj

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_file)
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    return list_anchors()


def _parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Clean stylized 3D stage builder.")
    parser.add_argument("--test-render", type=str, default="", help="Render stage overview PNG.")
    parser.add_argument("--set", dest="set_name", type=str, default="stage")
    parser.add_argument("--engine", type=str, default="BLENDER_EEVEE")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--assets", type=str, default="", help="Optional scene_assets.json manifest path.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_cli_args()
    if args.test_render:
        names = render_phase2_test(
            args.test_render,
            set_name=args.set_name,
            engine=args.engine,
            samples=args.samples,
            assets_manifest=args.assets or None,
        )
        print("ANCHORS:", names)
