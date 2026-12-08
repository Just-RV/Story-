"""Orthographic RGBA sprite baker and sprite-sheet generator for stylized toon characters."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    import bpy
    from mathutils import Euler, Vector
    from lib.character import (
        apply_preset,
        get_idle_pose,
        get_walk_pose,
        make_character,
        set_face,
        set_pose,
    )
    from lib.toon import parse_color
except ImportError:
    bpy = None
    Euler = Vector = None

if TYPE_CHECKING:
    import bpy


ORTHO_SCALE = 2.05
CAM_CENTER_Z = 0.88
DEFAULT_RES = 1024

EXPRESSION_SPECS: list[dict] = [
    {"name": "neutral", "pose": "idle", "eyes": "open", "mouth": "closed", "brow_lift": 0.0, "brow_angry": 0.0},
    {"name": "talking", "pose": "idle", "eyes": "open", "mouth": "A", "brow_lift": 0.15, "brow_angry": 0.0},
    {"name": "talking_E", "pose": "idle", "eyes": "open", "mouth": "E", "brow_lift": 0.05, "brow_angry": 0.0},
    {"name": "talking_O", "pose": "idle", "eyes": "open", "mouth": "O", "brow_lift": 0.15, "brow_angry": 0.0},
    {"name": "talking_MB", "pose": "idle", "eyes": "open", "mouth": "M/B", "brow_lift": 0.0, "brow_angry": 0.0},
    {"name": "smiling", "pose": "idle", "eyes": "open", "mouth": "smile", "brow_lift": 0.0, "brow_angry": 0.0},
    {"name": "happy", "pose": "idle", "eyes": "happy-arc", "mouth": "smile", "brow_lift": 0.10, "brow_angry": 0.0},
    {"name": "surprised", "pose": "idle", "eyes": "wide", "mouth": "O", "brow_lift": 1.0, "brow_angry": 0.0},
    {"name": "angry", "pose": "idle", "eyes": "angry", "mouth": "closed", "brow_lift": 0.0, "brow_angry": 1.0},
    {"name": "blink", "pose": "idle", "eyes": "blink", "mouth": "closed", "brow_lift": 0.0, "brow_angry": 0.0},
]

GESTURE_SPECS: list[dict] = [
    {"name": "wave", "pose": "wave", "eyes": "happy-arc", "mouth": "smile", "brow_lift": 0.15, "brow_angry": 0.0},
    {"name": "point", "pose": "point", "eyes": "open", "mouth": "A", "brow_lift": 0.25, "brow_angry": 0.0},
    {"name": "point_l", "pose": "point_l", "eyes": "open", "mouth": "A", "brow_lift": 0.25, "brow_angry": 0.0},
    {"name": "shrug", "pose": "shrug", "eyes": "wide", "mouth": "O", "brow_lift": 0.70, "brow_angry": 0.0},
    {"name": "arms_up", "pose": "arms_up", "eyes": "happy-arc", "mouth": "A", "brow_lift": 0.85, "brow_angry": 0.0},
    {"name": "hand_on_chest", "pose": "hand_on_chest", "eyes": "open", "mouth": "smile", "brow_lift": 0.10, "brow_angry": 0.0},
    {"name": "nod", "pose": "nod", "eyes": "open", "mouth": "smile", "brow_lift": 0.0, "brow_angry": 0.0},
]

ANGLES: dict[str, float] = {
    "front": 0.0,
    "three_quarter": -30.0,
}


def _setup_ortho_sprite_stage(scene: "bpy.types.Scene", resolution: int, samples: int) -> "bpy.types.Object":
    """Configure transparent RGBA orthographic studio lighting with zero floor/backdrop meshes."""
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.film_transparent = True
    scene.render.resolution_x = int(resolution)
    scene.render.resolution_y = int(resolution)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = int(samples)

    # Neutral ambient world (transparent in alpha, illuminates shaded diffuse smoothly)
    world = bpy.data.worlds.new("SpriteBakeWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = parse_color("#DFE7F0")
    bg.inputs["Strength"].default_value = 0.42
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    col = scene.collection

    # Key sun light from upper front-right for crisp 3-band toon contrast
    sun_data = bpy.data.lights.new("BakeKeySun", type="SUN")
    sun_data.energy = 2.85
    sun_data.color = parse_color("#FFF4DF")[:3]
    sun_data.angle = math.radians(3.0)
    sun = bpy.data.objects.new("BakeKeySun", sun_data)
    sun.location = (4.0, -4.0, 6.0)
    sun.rotation_euler = (math.radians(48.0), math.radians(10.0), math.radians(-34.0))
    col.objects.link(sun)

    # Cool sky fill from front-left
    fill_data = bpy.data.lights.new("BakeFill", type="AREA")
    fill_data.energy = 30.0
    fill_data.size = 5.5
    fill_data.color = parse_color("#D0E4FB")[:3]
    fill = bpy.data.objects.new("BakeFill", fill_data)
    fill.location = (-3.6, -4.2, 2.4)
    fill.rotation_euler = (Vector((0.0, 0.0, 0.9)) - fill.location).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(fill)

    # Back rim light for crisp toon rim highlight
    rim_data = bpy.data.lights.new("BakeRim", type="AREA")
    rim_data.energy = 36.0
    rim_data.size = 4.5
    rim_data.color = parse_color("#FFF1D0")[:3]
    rim = bpy.data.objects.new("BakeRim", rim_data)
    rim.location = (-1.0, 3.8, 2.8)
    rim.rotation_euler = (Vector((0.0, 0.0, 1.0)) - rim.location).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(rim)

    # Orthographic camera locked straight-on along +Y
    cam_data = bpy.data.cameras.new("OrthoSpriteCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ORTHO_SCALE
    cam_data.clip_start = 0.1
    cam_data.clip_end = 50.0
    cam = bpy.data.objects.new("OrthoSpriteCam", cam_data)
    cam.location = (0.0, -5.0, CAM_CENTER_Z)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    col.objects.link(cam)
    scene.camera = cam
    return cam


def bake_sprites_inside_blender(
    char_config_path: str | Path,
    sprites_root: str | Path,
    resolution: int = DEFAULT_RES,
    samples: int = 24,
    idle_frames: int = 4,
    walk_frames: int = 6,
) -> dict:
    """Inside Blender: render all expression, gesture, idle, and walk sprites with transparent RGBA."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _setup_ortho_sprite_stage(scene, resolution=resolution, samples=samples)

    rig = make_character(char_config_path, position=(0.0, 0.0, 0.0))
    char_name = rig["name"]
    arm_obj = rig["armature"]

    out_root = Path(sprites_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    rendered_entries: list[dict] = []
    t0 = time.perf_counter()

    def _render_state(angle_name: str, turn_z: float, state_name: str, pose_dict: dict | str, eyes: str, mouth: str, brow_lift: float = 0.0, brow_angry: float = 0.0) -> str:
        angle_dir = out_root / angle_name
        angle_dir.mkdir(parents=True, exist_ok=True)
        out_png = angle_dir / f"{state_name}.png"

        if isinstance(pose_dict, str):
            apply_preset(rig, pose_dict)
        else:
            set_pose(rig, **pose_dict)
        arm_obj.rotation_euler = Euler((0.0, 0.0, math.radians(turn_z)), "XYZ")
        set_face(rig, eyes=eyes, mouth=mouth, brow_lift=brow_lift, brow_angry=brow_angry)
        bpy.context.view_layer.update()

        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rel_path = f"{angle_name}/{state_name}.png"
        rendered_entries.append({"angle": angle_name, "state": state_name, "file": rel_path})
        return str(out_png)

    for angle_name, turn_z in ANGLES.items():
        # Expressions / mouth / eye states
        for spec in EXPRESSION_SPECS:
            _render_state(
                angle_name,
                turn_z,
                spec["name"],
                spec["pose"],
                spec["eyes"],
                spec["mouth"],
                brow_lift=spec["brow_lift"],
                brow_angry=spec["brow_angry"],
            )

        # Gestures
        for spec in GESTURE_SPECS:
            _render_state(
                angle_name,
                turn_z,
                spec["name"],
                spec["pose"],
                spec["eyes"],
                spec["mouth"],
                brow_lift=spec["brow_lift"],
                brow_angry=spec["brow_angry"],
            )

        # Idle cycle (4 frames)
        for i in range(idle_frames):
            phase = 2.0 * math.pi * (i / idle_frames)
            _render_state(
                angle_name,
                turn_z,
                f"idle_{i:02d}",
                get_idle_pose(phase),
                "open",
                "smile",
            )

        # Walk cycle (6 frames)
        for i in range(walk_frames):
            phase = 2.0 * math.pi * (i / walk_frames)
            _render_state(
                angle_name,
                turn_z,
                f"walk_{i:02d}",
                get_walk_pose(phase),
                "open",
                "smile",
            )

    elapsed = round(time.perf_counter() - t0, 2)
    ground_pixel_from_bottom = (0.0 - (CAM_CENTER_Z - ORTHO_SCALE * 0.5)) / ORTHO_SCALE
    manifest = {
        "character": char_name,
        "resolution": [int(resolution), int(resolution)],
        "ortho_scale": ORTHO_SCALE,
        "cam_center_z": CAM_CENTER_Z,
        "ground_offset_frac": round(ground_pixel_from_bottom, 5),
        "angles": list(ANGLES.keys()),
        "expressions": [s["name"] for s in EXPRESSION_SPECS],
        "gestures": [s["name"] for s in GESTURE_SPECS],
        "idle_frames": int(idle_frames),
        "walk_frames": int(walk_frames),
        "sprite_count": len(rendered_entries),
        "bake_seconds": elapsed,
        "sec_per_sprite": round(elapsed / max(1, len(rendered_entries)), 3),
        "sprites": rendered_entries,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _make_checkerboard(w: int, h: int, cell: int = 18):
    from PIL import Image

    img = Image.new("RGB", (w, h), (234, 238, 244))
    px = img.load()
    c1 = (232, 236, 242)
    c2 = (214, 220, 229)
    for y in range(h):
        by = (y // cell) % 2
        for x in range(w):
            px[x, y] = c1 if ((x // cell) % 2 == by) else c2
    return img


def build_sprite_sheet_preview(
    sprites_root: str | Path,
    output_png: str | Path,
) -> Path:
    """Assemble an annotated RGBA-over-checkerboard sprite sheet + 2.5x edge zoom check."""
    from PIL import Image, ImageDraw, ImageFont

    root = Path(sprites_root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    out_file = Path(output_png).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 28)
        font_hdr = ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 22)
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 17)
    except Exception:
        font_title = font_hdr = font_lbl = ImageFont.load_default()

    sheet_w = 1960
    hero_h = 470
    cell_sz = 176
    lbl_h = 28
    pad = 14
    hdr_h = 40

    # Rows:
    # 0: Hero comparison (Front vs 3/4 + 2.5x outline zoom crop)
    # 1: Front Expressions (10)
    # 2: Front Gestures + Idle (7 gestures + 3 idle = 10)
    # 3: Walk Cycle (6) + Idle Cycle (4) -> or Walk (6) + 3/4 Key States (4)? Let's show Walk (6) + Idle (4) = 10
    # 4: 3/4 Angle Showcase (10 states)
    row_items = [
        (
            "FRONT: EXPRESSIONS & LIP-SYNC STATES (1024x1024 RGBA)",
            [(name, root / "front" / f"{name}.png") for name in manifest["expressions"]],
        ),
        (
            "FRONT: GESTURES & POSES",
            [(name, root / "front" / f"{name}.png") for name in manifest["gestures"]],
        ),
        (
            "FRONT: IDLE (4f) & WALK CYCLE (6f)",
            [(f"idle_{i:02d}", root / "front" / f"idle_{i:02d}.png") for i in range(manifest["idle_frames"])]
            + [(f"walk_{i:02d}", root / "front" / f"walk_{i:02d}.png") for i in range(manifest["walk_frames"])],
        ),
        (
            "3/4 ANGLE: KEY EXPRESSIONS, GESTURES & WALK",
            [
                (name, root / "three_quarter" / f"{name}.png")
                for name in ("neutral", "talking", "smiling", "surprised", "angry", "wave", "point", "shrug", "arms_up", "walk_01")
            ],
        ),
    ]

    row_block_h = hdr_h + cell_sz + lbl_h + pad
    sheet_h = 60 + hero_h + len(row_items) * row_block_h + 24

    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 28, 36))
    draw = ImageDraw.Draw(sheet)

    title = (
        f"SPRITE BAKE SHEET: '{manifest['character']}'  |  "
        f"{manifest['resolution'][0]}x{manifest['resolution'][1]} RGBA Ortho  |  "
        f"{manifest['sprite_count']} sprites ({manifest['sec_per_sprite']:.2f}s/sprite)"
    )
    draw.text((28, 16), title, fill=(255, 255, 255), font=font_title)

    # Top Hero Section: Front (smiling), 3/4 (wave), and 2.5x Edge Zoom Crop
    y_hero = 60
    hero_sz = 420
    front_hi = Image.open(root / "front" / "smiling.png").convert("RGBA")
    tq_hi = Image.open(root / "three_quarter" / "wave.png").convert("RGBA")

    # 2.5x edge check crop on upper-left head/cap/shoulder outline of 1024x1024 front sprite
    crop_box = (240, 120, 650, 530)
    zoom_crop = front_hi.crop(crop_box).resize((hero_sz, hero_sz), Image.Resampling.NEAREST)

    hero_panels = [
        ("STRAIGHT-ON FRONT (smiling)", front_hi.resize((hero_sz, hero_sz), Image.Resampling.LANCZOS), 70),
        ("3/4 ANGLE (wave)", tq_hi.resize((hero_sz, hero_sz), Image.Resampling.LANCZOS), 540),
        ("2.5x EDGE CHECK (1024px outline & alpha)", zoom_crop, 1010),
    ]
    for h_label, h_img, hx in hero_panels:
        chk = _make_checkerboard(hero_sz, hero_sz, cell=20)
        chk.paste(h_img, (0, 0), h_img)
        draw.rounded_rectangle([hx - 3, y_hero - 3, hx + hero_sz + 3, y_hero + hero_sz + 36], radius=10, fill=(38, 44, 56))
        sheet.paste(chk, (hx, y_hero))
        tw = draw.textlength(h_label, font=font_lbl)
        draw.text((hx + (hero_sz - tw) * 0.5, y_hero + hero_sz + 8), h_label, fill=(242, 245, 250), font=font_lbl)

    # Metadata summary card on top-right
    mx = 1480
    draw.rounded_rectangle([mx, y_hero, sheet_w - 28, y_hero + hero_sz + 32], radius=12, fill=(34, 40, 52), outline=(66, 78, 98), width=2)
    meta_lines = [
        "BAKE SPECS",
        f"Camera: ORTHO (scale={manifest['ortho_scale']}m)",
        f"Center Z: {manifest['cam_center_z']}m",
        f"Ground line: {manifest['ground_offset_frac']*100:.1f}% from bottom",
        f"Resolution: {manifest['resolution'][0]}x{manifest['resolution'][1]} RGBA",
        f"Angles: {', '.join(manifest['angles'])}",
        f"Expressions: {len(manifest['expressions'])}",
        f"Gestures: {len(manifest['gestures'])}",
        f"Idle / Walk: {manifest['idle_frames']}f / {manifest['walk_frames']}f",
        f"Total baked: {manifest['sprite_count']} PNGs",
        "Shader: 3-band ShaderToRGB",
        "Outline: Inverted-Hull Solidify",
    ]
    for li, line in enumerate(meta_lines):
        fnt = font_hdr if li == 0 else font_lbl
        col = (242, 193, 78) if li == 0 else (225, 232, 240)
        draw.text((mx + 20, y_hero + 18 + li * 34), line, fill=col, font=fnt)

    # Sprite Grid Rows
    y_cur = y_hero + hero_h + 12
    for row_title, items in row_items:
        draw.text((28, y_cur + 6), row_title, fill=(242, 193, 78), font=font_hdr)
        y_cells = y_cur + hdr_h
        for idx, (lbl, img_path) in enumerate(items):
            cx = 28 + idx * (cell_sz + pad)
            sp = Image.open(img_path).convert("RGBA").resize((cell_sz, cell_sz), Image.Resampling.LANCZOS)
            chk = _make_checkerboard(cell_sz, cell_sz, cell=14)
            chk.paste(sp, (0, 0), sp)
            draw.rounded_rectangle([cx - 2, y_cells - 2, cx + cell_sz + 2, y_cells + cell_sz + lbl_h], radius=8, fill=(38, 44, 56))
            sheet.paste(chk, (cx, y_cells))
            tw = draw.textlength(lbl, font=font_lbl)
            draw.text((cx + (cell_sz - tw) * 0.5, y_cells + cell_sz + 4), lbl, fill=(242, 245, 250), font=font_lbl)
        y_cur += row_block_h

    sheet.save(out_file)
    return out_file


def bake_character_sprites(
    char_config_path: str | Path = "characters/narrator.json",
    config_path: str | Path = "config.json",
    resolution: int = DEFAULT_RES,
    samples: int = 24,
    supersample: int = 1,
    sheet_out: str | Path | None = None,
) -> dict:
    """Host entrypoint: run headless Blender to bake sprites, optionally downsample, and build sheet."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    char_cfg = json.loads(Path(char_config_path).read_text(encoding="utf-8"))
    char_name = str(char_cfg.get("name", Path(char_config_path).stem))
    sprites_root = Path(_PROJECT_ROOT) / "assets" / "characters" / char_name / "sprites"

    render_res = int(resolution) * max(1, int(supersample))
    cmd = [
        cfg["blender_path"],
        "--factory-startup",
        "-b",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        "--inside-blender-bake",
        "--char-config",
        str(Path(char_config_path).resolve()),
        "--sprites-dir",
        str(sprites_root),
        "--resolution",
        str(render_res),
        "--samples",
        str(samples),
    ]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender sprite bake failed with exit code {proc.returncode}")

    if supersample > 1:
        from PIL import Image

        for png_file in sprites_root.rglob("*.png"):
            im = Image.open(png_file).convert("RGBA")
            im = im.resize((int(resolution), int(resolution)), Image.Resampling.LANCZOS)
            im.save(png_file)
        manifest_path = sprites_root / "manifest.json"
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        m["resolution"] = [int(resolution), int(resolution)]
        m["supersample"] = int(supersample)
        manifest_path.write_text(json.dumps(m, indent=2), encoding="utf-8")

    manifest = json.loads((sprites_root / "manifest.json").read_text(encoding="utf-8"))
    sheet_path = Path(sheet_out) if sheet_out else (sprites_root.parent / "sprite_sheet.png")
    built_sheet = build_sprite_sheet_preview(sprites_root, sheet_path)
    manifest["sprite_sheet"] = str(built_sheet)
    return manifest


def _parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        sub_argv = argv[argv.index("--") + 1 :]
    else:
        sub_argv = argv[1:]
    parser = argparse.ArgumentParser(description="Orthographic RGBA character sprite baker.")
    parser.add_argument("--inside-blender-bake", action="store_true")
    parser.add_argument("--char-config", type=str, default="characters/narrator.json")
    parser.add_argument("--sprites-dir", type=str, default="assets/characters/narrator/sprites")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RES)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--supersample", type=int, default=1)
    parser.add_argument("--sheet-out", type=str, default="out/sprite_sheet.png")
    return parser.parse_args(sub_argv)


if __name__ == "__main__":
    args = _parse_cli_args()
    if args.inside_blender_bake:
        res = bake_sprites_inside_blender(
            args.char_config,
            args.sprites_dir,
            resolution=args.resolution,
            samples=args.samples,
        )
        print("SPRITE_BAKE_DONE:", res["sprite_count"], res["bake_seconds"])
    else:
        res = bake_character_sprites(
            args.char_config,
            resolution=args.resolution,
            samples=args.samples,
            supersample=args.supersample,
            sheet_out=args.sheet_out,
        )
        print("SPRITE_BAKE_COMPLETE:", json.dumps({
            "character": res["character"],
            "sprite_count": res["sprite_count"],
            "bake_seconds": res["bake_seconds"],
            "sec_per_sprite": res["sec_per_sprite"],
            "sprite_sheet": res["sprite_sheet"],
        }))
