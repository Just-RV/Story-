"""Procedural toon shading, rim lighting, and inverted-hull outline helpers for Blender (bpy)."""

from __future__ import annotations

from typing import Iterable

import bpy


DEFAULT_OUTLINE_COLOR = "#18121E"
DEFAULT_RIM_COLOR = "#FFE4AE"


def to_frame(seconds: float, fps: int = 30) -> int:
    """Convert seconds to a clamped integer frame (>= 1) using round()."""
    return max(1, round(float(seconds) * float(fps)))


def _srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def parse_color(color: str | Iterable[float]) -> tuple[float, float, float, float]:
    """Convert a hex color ('#RRGGBB') or RGB(A) sequence to linear RGBA."""
    if isinstance(color, str):
        hex_str = color.strip().lstrip("#")
        if len(hex_str) == 3:
            hex_str = "".join(ch * 2 for ch in hex_str)
        if len(hex_str) not in (6, 8):
            raise ValueError(f"Unsupported hex color: {color!r}")
        r = int(hex_str[0:2], 16) / 255.0
        g = int(hex_str[2:4], 16) / 255.0
        b = int(hex_str[4:6], 16) / 255.0
        a = int(hex_str[6:8], 16) / 255.0 if len(hex_str) == 8 else 1.0
        return (
            _srgb_channel_to_linear(r),
            _srgb_channel_to_linear(g),
            _srgb_channel_to_linear(b),
            a,
        )

    vals = list(color)
    if len(vals) == 3:
        vals.append(1.0)
    if len(vals) != 4:
        raise ValueError(f"Color sequence must have 3 or 4 components, got {vals!r}")
    return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))


def _mix_rgba_node(
    nt: bpy.types.NodeTree,
    blend_type: str = "MIX",
    clamp_result: bool = True,
    location: tuple[float, float] = (0.0, 0.0),
):
    """Create a ShaderNodeMix configured for RGBA and return (node, fac_in, col_a, col_b, out)."""
    node = nt.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = blend_type
    node.clamp_factor = True
    node.clamp_result = clamp_result
    node.location = location

    fac_socket = node.inputs[0]
    rgba_inputs = [s for s in node.inputs if s.type == "RGBA"]
    rgba_outputs = [s for s in node.outputs if s.type == "RGBA"]
    return node, fac_socket, rgba_inputs[0], rgba_inputs[1], rgba_outputs[0]


def get_outline_material(
    name: str = "ToonOutlineMat",
    color: str | Iterable[float] = DEFAULT_OUTLINE_COLOR,
) -> bpy.types.Material:
    """Return a backface-culled dark emissive material for inverted-hull outlines."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    rgba = parse_color(color)
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True

    mat.use_backface_culling = True
    if hasattr(mat, "use_backface_culling_shadow"):
        mat.use_backface_culling_shadow = True
    if hasattr(mat, "use_backface_culling_lightprobe_volume"):
        mat.use_backface_culling_lightprobe_volume = True

    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (260, 0)

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.location = (40, 0)
    emit.inputs["Color"].default_value = rgba
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
    return mat


def build_toon_shading_chain(
    nt: bpy.types.NodeTree,
    base_color_socket_or_rgba,
    shadow_tint: float | tuple[float, float, float] = (0.42, 0.39, 0.60),
    mid_tint: tuple[float, float, float] = (0.77, 0.75, 0.80),
    light_tint: tuple[float, float, float] = (1.05, 1.02, 0.96),
    band_positions: tuple[float, float, float] = (0.0, 0.21, 0.54),
    rim_strength: float = 0.26,
    rim_color: str | Iterable[float] = DEFAULT_RIM_COLOR,
    highlight_boost: float = 0.0,
    normal_socket: bpy.types.NodeSocket | None = None,
) -> tuple[bpy.types.Node, bpy.types.NodeSocket]:
    """Build a 3-band CONSTANT Shader-to-RGB + rim light chain on a ShaderNodeTree.

    Returns (output_node, surface_color_socket_or_emission_node) already connected to OutputMaterial.
    """
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (820, 0)

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.location = (600, 0)
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])

    # 1. Pure white diffuse BSDF -> ShaderToRGB captures scene light + shadows cleanly
    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.location = (-560, 120)
    diffuse.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    diffuse.inputs["Roughness"].default_value = 0.85
    if normal_socket is not None:
        nt.links.new(normal_socket, diffuse.inputs["Normal"])

    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    s2r.location = (-360, 120)
    nt.links.new(diffuse.outputs["BSDF"], s2r.inputs["Shader"])

    # 2. 3-band CONSTANT ColorRamp (shadow, midtone, light)
    if isinstance(shadow_tint, (int, float)):
        st = float(shadow_tint)
        shadow_rgba = (st * 0.92, st * 0.88, min(1.0, st * 1.18), 1.0)
    else:
        shadow_rgba = (float(shadow_tint[0]), float(shadow_tint[1]), float(shadow_tint[2]), 1.0)

    mid_rgba = (float(mid_tint[0]), float(mid_tint[1]), float(mid_tint[2]), 1.0)
    light_rgba = (float(light_tint[0]), float(light_tint[1]), float(light_tint[2]), 1.0)

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-140, 120)
    ramp.color_ramp.interpolation = "CONSTANT"
    elts = ramp.color_ramp.elements
    elts[0].position = float(band_positions[0])
    elts[0].color = shadow_rgba
    elts[1].position = float(band_positions[1])
    elts[1].color = mid_rgba
    light_elt = elts.new(float(band_positions[2]))
    light_elt.color = light_rgba
    nt.links.new(s2r.outputs["Color"], ramp.inputs["Fac"])

    # 3. Multiply base albedo color by 3-band stepped lighting multiplier
    mul_node, mul_fac, mul_a, mul_b, mul_out = _mix_rgba_node(
        nt, blend_type="MULTIPLY", clamp_result=False, location=(120, 120)
    )
    mul_fac.default_value = 1.0
    if isinstance(base_color_socket_or_rgba, bpy.types.NodeSocket):
        nt.links.new(base_color_socket_or_rgba, mul_a)
    else:
        mul_a.default_value = base_color_socket_or_rgba
    nt.links.new(ramp.outputs["Color"], mul_b)

    current_out = mul_out

    # 4. Subtle directional Fresnel rim light term
    if rim_strength > 0.0:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.location = (-360, -180)
        lw.inputs["Blend"].default_value = 0.28

        rim_ramp = nt.nodes.new("ShaderNodeValToRGB")
        rim_ramp.location = (-140, -180)
        rim_ramp.color_ramp.interpolation = "CONSTANT"
        r_elts = rim_ramp.color_ramp.elements
        r_elts[0].position = 0.0
        r_elts[0].color = (0.0, 0.0, 0.0, 1.0)
        r_elts[1].position = 0.67
        r_elts[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])

        # Mask rim by scene illumination so shadow-side feet don't glow unnaturally
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        bw.location = (-360, -340)
        nt.links.new(s2r.outputs["Color"], bw.inputs["Color"])

        lit_mask = nt.nodes.new("ShaderNodeValToRGB")
        lit_mask.location = (-140, -340)
        lit_mask.color_ramp.interpolation = "LINEAR"
        lm_elts = lit_mask.color_ramp.elements
        lm_elts[0].position = 0.14
        lm_elts[0].color = (0.20, 0.20, 0.20, 1.0)
        lm_elts[1].position = 0.45
        lm_elts[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(bw.outputs["Val"], lit_mask.inputs["Fac"])

        rim_mul = nt.nodes.new("ShaderNodeMath")
        rim_mul.operation = "MULTIPLY"
        rim_mul.location = (120, -200)
        nt.links.new(rim_ramp.outputs["Color"], rim_mul.inputs[0])
        nt.links.new(lit_mask.outputs["Color"], rim_mul.inputs[1])

        rim_scale = nt.nodes.new("ShaderNodeMath")
        rim_scale.operation = "MULTIPLY"
        rim_scale.location = (260, -200)
        nt.links.new(rim_mul.outputs["Value"], rim_scale.inputs[0])
        rim_scale.inputs[1].default_value = float(rim_strength)

        _, rim_fac, rim_a, rim_b, rim_out = _mix_rgba_node(
            nt, blend_type="ADD", clamp_result=True, location=(390, 40)
        )
        nt.links.new(rim_scale.outputs["Value"], rim_fac)
        nt.links.new(current_out, rim_a)
        rim_b.default_value = parse_color(rim_color)
        current_out = rim_out

    # 5. Optional stepped specular highlight chip (boots, metal, hair, buttons)
    if highlight_boost > 0.0:
        spec_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        spec_bsdf.location = (-560, -520)
        spec_bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        spec_bsdf.inputs["Roughness"].default_value = 0.22
        if "Specular IOR Level" in spec_bsdf.inputs:
            spec_bsdf.inputs["Specular IOR Level"].default_value = 0.65

        spec_s2r = nt.nodes.new("ShaderNodeShaderToRGB")
        spec_s2r.location = (-360, -520)
        nt.links.new(spec_bsdf.outputs["BSDF"], spec_s2r.inputs["Shader"])

        spec_ramp = nt.nodes.new("ShaderNodeValToRGB")
        spec_ramp.location = (-140, -520)
        spec_ramp.color_ramp.interpolation = "CONSTANT"
        sp_elts = spec_ramp.color_ramp.elements
        sp_elts[0].position = 0.0
        sp_elts[0].color = (0.0, 0.0, 0.0, 1.0)
        sp_elts[1].position = 0.55
        sp_elts[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(spec_s2r.outputs["Color"], spec_ramp.inputs["Fac"])

        spec_mul = nt.nodes.new("ShaderNodeMath")
        spec_mul.operation = "MULTIPLY"
        spec_mul.location = (120, -520)
        nt.links.new(spec_ramp.outputs["Color"], spec_mul.inputs[0])
        spec_mul.inputs[1].default_value = float(highlight_boost)

        _, sp_fac, sp_a, sp_b, sp_out = _mix_rgba_node(
            nt, blend_type="ADD", clamp_result=True, location=(490, -80)
        )
        nt.links.new(spec_mul.outputs["Value"], sp_fac)
        nt.links.new(current_out, sp_a)
        sp_b.default_value = (1.0, 0.96, 0.88, 1.0)
        current_out = sp_out

    nt.links.new(current_out, emit.inputs["Color"])
    return out_node, emit


def make_toon_material(
    name: str,
    color: str | Iterable[float],
    shadow_tint: float | tuple[float, float, float] = (0.42, 0.39, 0.60),
    flat_unlit: bool = False,
    rim_strength: float = 0.26,
    rim_color: str | Iterable[float] = DEFAULT_RIM_COLOR,
    highlight_boost: float = 0.0,
) -> bpy.types.Material:
    """Create a stepped 3-band Shader-to-RGB toon material with subtle rim light."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    rgba = parse_color(color)
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()

    if flat_unlit:
        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        out_node.location = (280, 0)
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.location = (60, 0)
        emit.inputs["Color"].default_value = rgba
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
        return mat

    build_toon_shading_chain(
        nt,
        rgba,
        shadow_tint=shadow_tint,
        rim_strength=rim_strength,
        rim_color=rim_color,
        highlight_boost=highlight_boost,
    )
    return mat


def make_toon_plaid_material(
    name: str,
    base_color: str | Iterable[float] = "#F6FAF9",
    stripe_color: str | Iterable[float] = "#4EB4AA",
    cross_color: str | Iterable[float] = "#2F8E85",
    scale: float = 16.0,
    shadow_tint: float | tuple[float, float, float] = (0.44, 0.42, 0.62),
    rim_strength: float = 0.24,
    rim_color: str | Iterable[float] = DEFAULT_RIM_COLOR,
) -> bpy.types.Material:
    """Create a procedural painterly plaid/check material fed into 3-band toon shading."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1350, 120)

    # Slight brush-like distortion on coordinates for hand-painted plaid warmth
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-1140, -60)
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    # Horizontal & vertical wave bands with soft brush painterly edges
    wave_x = nt.nodes.new("ShaderNodeTexWave")
    wave_x.location = (-1140, 260)
    wave_x.wave_type = "BANDS"
    wave_x.bands_direction = "X"
    wave_x.wave_profile = "SIN"
    wave_x.inputs["Scale"].default_value = float(scale)
    wave_x.inputs["Distortion"].default_value = 1.4
    wave_x.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], wave_x.inputs["Vector"])

    wave_z = nt.nodes.new("ShaderNodeTexWave")
    wave_z.location = (-1140, 80)
    wave_z.wave_type = "BANDS"
    wave_z.bands_direction = "Z"
    wave_z.wave_profile = "SIN"
    wave_z.inputs["Scale"].default_value = float(scale)
    wave_z.inputs["Distortion"].default_value = 1.4
    wave_z.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], wave_z.inputs["Vector"])

    # Soft painterly bands
    def _band_ramp(src_sock, loc):
        r = nt.nodes.new("ShaderNodeValToRGB")
        r.location = loc
        r.color_ramp.interpolation = "B_SPLINE"
        r.color_ramp.elements[0].position = 0.30
        r.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        r.color_ramp.elements[1].position = 0.70
        r.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(src_sock, r.inputs["Fac"])
        return r.outputs["Color"]

    band_x = _band_ramp(wave_x.outputs["Fac"], (-920, 260))
    band_z = _band_ramp(wave_z.outputs["Fac"], (-920, 80))

    # Modulate stripe intensity with brush-stroke noise
    noise_ramp = nt.nodes.new("ShaderNodeValToRGB")
    noise_ramp.location = (-920, -80)
    noise_ramp.color_ramp.elements[0].position = 0.25
    noise_ramp.color_ramp.elements[0].color = (0.55, 0.55, 0.55, 1.0)
    noise_ramp.color_ramp.elements[1].position = 0.72
    noise_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(noise.outputs["Fac"], noise_ramp.inputs["Fac"])

    # Mix Base -> Stripe X -> Stripe Z -> Dark Cross intersection
    _, f1, a1, b1, out1 = _mix_rgba_node(nt, blend_type="MIX", location=(-720, 220))
    nt.links.new(band_x, f1)
    a1.default_value = parse_color(base_color)
    b1.default_value = parse_color(stripe_color)

    _, f2, a2, b2, out2 = _mix_rgba_node(nt, blend_type="MIX", location=(-540, 220))
    nt.links.new(band_z, f2)
    nt.links.new(out1, a2)
    b2.default_value = parse_color(stripe_color)

    cross_mul = nt.nodes.new("ShaderNodeMath")
    cross_mul.operation = "MULTIPLY"
    cross_mul.location = (-720, 40)
    nt.links.new(band_x, cross_mul.inputs[0])
    nt.links.new(band_z, cross_mul.inputs[1])

    cross_tex = nt.nodes.new("ShaderNodeMath")
    cross_tex.operation = "MULTIPLY"
    cross_tex.location = (-540, 40)
    nt.links.new(cross_mul.outputs["Value"], cross_tex.inputs[0])
    nt.links.new(noise_ramp.outputs["Color"], cross_tex.inputs[1])

    _, f3, a3, b3, out3 = _mix_rgba_node(nt, blend_type="MIX", location=(-360, 180))
    nt.links.new(cross_tex.outputs["Value"], f3)
    nt.links.new(out2, a3)
    b3.default_value = parse_color(cross_color)

    build_toon_shading_chain(
        nt,
        out3,
        shadow_tint=shadow_tint,
        rim_strength=rim_strength,
        rim_color=rim_color,
        highlight_boost=0.0,
    )
    return mat


def add_inverted_hull_outline(
    obj: bpy.types.Object,
    thickness: float = 0.0085,
    outline_mat: bpy.types.Material | None = None,
    bevel_width: float = 0.0,
    bevel_segments: int = 2,
) -> bpy.types.Object:
    """Apply optional hard-edge bevel and inverted-hull Solidify outline to a mesh object."""
    if obj.type != "MESH":
        return obj

    if bevel_width > 0.0:
        bev = obj.modifiers.new("BevelHighlight", "BEVEL")
        bev.width = float(bevel_width)
        bev.segments = int(bevel_segments)
        bev.limit_method = "ANGLE"
        bev.angle_limit = 0.523599  # 30 deg

    if thickness <= 0.0:
        return obj

    omat = outline_mat or get_outline_material()
    if len(obj.data.materials) == 0:
        obj.data.materials.append(make_toon_material(f"{obj.name}_default_mat", "#CCCCCC"))

    # Material slot index for outline shell
    mat_idx = None
    for idx, m in enumerate(obj.data.materials):
        if m == omat:
            mat_idx = idx
            break
    if mat_idx is None:
        obj.data.materials.append(omat)
        mat_idx = len(obj.data.materials) - 1

    sol = obj.modifiers.new("ToonOutline", "SOLIDIFY")
    sol.thickness = float(thickness)
    sol.offset = 1.0
    sol.use_flip_normals = True
    sol.use_rim = False
    sol.material_offset = mat_idx
    return obj


def _load_image_cached(image_or_path: bpy.types.Image | str, colorspace: str = "sRGB") -> bpy.types.Image:
    """Resolve an existing bpy.data.Image or load an image file from disk once."""
    if isinstance(image_or_path, bpy.types.Image):
        if colorspace and hasattr(image_or_path, "colorspace_settings"):
            try:
                image_or_path.colorspace_settings.name = colorspace
            except Exception:
                pass
        return image_or_path

    img_path = str(image_or_path)
    img = bpy.data.images.load(img_path, check_existing=True)
    if colorspace and hasattr(img, "colorspace_settings"):
        try:
            img.colorspace_settings.name = colorspace
        except Exception:
            pass
    return img


def make_toon_texture_material(
    name: str,
    color_map: bpy.types.Image | str,
    normal_map: bpy.types.Image | str | None = None,
    normal_strength: float = 0.35,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    coord_mode: str = "UV",
    use_box_projection: bool = False,
    tint: str | Iterable[float] = (1.0, 1.0, 1.0, 1.0),
    tint_mix: float = 0.0,
    tint_blend_type: str = "MULTIPLY",
    value_gain: float = 1.0,
    saturation: float = 1.0,
    shadow_tint: float | tuple[float, float, float] = (0.44, 0.40, 0.62),
    rim_strength: float = 0.16,
    rim_color: str | Iterable[float] = DEFAULT_RIM_COLOR,
    highlight_boost: float = 0.0,
) -> bpy.types.Material:
    """Create a 3-band Shader-to-RGB toon material driven by an albedo (+ optional normal) texture."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing

    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1320, 120)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-1120, 120)
    mapping.inputs["Scale"].default_value = (float(uv_scale[0]), float(uv_scale[1]), 1.0)
    coord_socket = tc.outputs.get(coord_mode, tc.outputs["UV"])
    nt.links.new(coord_socket, mapping.inputs["Vector"])

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-880, 180)
    tex.image = _load_image_cached(color_map, colorspace="sRGB")
    if use_box_projection:
        tex.projection = "BOX"
        tex.projection_blend = 0.25
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])

    base_socket = tex.outputs["Color"]
    if value_gain != 1.0 or saturation != 1.0:
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.location = (-710, 180)
        hsv.inputs["Saturation"].default_value = float(saturation)
        hsv.inputs["Value"].default_value = float(value_gain)
        nt.links.new(base_socket, hsv.inputs["Color"])
        base_socket = hsv.outputs["Color"]

    if tint_mix > 0.0:
        _, mf, ma, mb, mout = _mix_rgba_node(nt, blend_type=tint_blend_type, clamp_result=True, location=(-560, 180))
        mf.default_value = float(tint_mix)
        nt.links.new(base_socket, ma)
        mb.default_value = parse_color(tint)
        base_socket = mout

    normal_socket = None
    if normal_map is not None and normal_strength > 0.0:
        n_tex = nt.nodes.new("ShaderNodeTexImage")
        n_tex.location = (-880, -140)
        n_tex.image = _load_image_cached(normal_map, colorspace="Non-Color")
        if use_box_projection:
            n_tex.projection = "BOX"
            n_tex.projection_blend = 0.25
        nt.links.new(mapping.outputs["Vector"], n_tex.inputs["Vector"])

        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-640, -140)
        nmap.inputs["Strength"].default_value = float(normal_strength)
        nt.links.new(n_tex.outputs["Color"], nmap.inputs["Color"])
        normal_socket = nmap.outputs["Normal"]

    build_toon_shading_chain(
        nt,
        base_socket,
        shadow_tint=shadow_tint,
        rim_strength=rim_strength,
        rim_color=rim_color,
        highlight_boost=highlight_boost,
        normal_socket=normal_socket,
    )
    return mat


def _find_upstream_image(socket: bpy.types.NodeSocket, visited: set[str] | None = None) -> bpy.types.Image | None:
    """Recursively find the first Image Texture feeding a shader socket."""
    if visited is None:
        visited = set()
    for link in getattr(socket, "links", ()):
        node = link.from_node
        if node.name in visited:
            continue
        visited.add(node.name)
        if node.bl_idname == "ShaderNodeTexImage" and getattr(node, "image", None) is not None:
            return node.image
        for inp in node.inputs:
            found = _find_upstream_image(inp, visited)
            if found is not None:
                return found
    return None


def _extract_source_albedo_and_normal(
    src_mat: bpy.types.Material | None,
) -> tuple[bpy.types.Image | None, tuple[float, float, float, float], bpy.types.Image | None]:
    """Extract base color image/RGBA and normal image from an imported PBR material."""
    fallback_rgba = (0.72, 0.66, 0.58, 1.0)
    if src_mat is None:
        return None, fallback_rgba, None

    if hasattr(src_mat, "diffuse_color"):
        c = src_mat.diffuse_color
        fallback_rgba = (float(c[0]), float(c[1]), float(c[2]), float(c[3]) if len(c) > 3 else 1.0)

    nt = getattr(src_mat, "node_tree", None)
    if nt is None:
        return None, fallback_rgba, None

    bsdf = None
    for node in nt.nodes:
        if node.bl_idname == "ShaderNodeBsdfPrincipled":
            bsdf = node
            break
    if bsdf is None:
        # Check any emission/diffuse node
        for node in nt.nodes:
            if "Color" in node.inputs:
                bsdf = node
                break
    if bsdf is None:
        return None, fallback_rgba, None

    base_inp = bsdf.inputs.get("Base Color") or bsdf.inputs.get("Color")
    color_img = _find_upstream_image(base_inp) if base_inp is not None else None
    if base_inp is not None and hasattr(base_inp, "default_value"):
        dv = base_inp.default_value
        fallback_rgba = (float(dv[0]), float(dv[1]), float(dv[2]), float(dv[3]) if len(dv) > 3 else 1.0)

    norm_inp = bsdf.inputs.get("Normal")
    normal_img = _find_upstream_image(norm_inp) if norm_inp is not None else None
    return color_img, fallback_rgba, normal_img


def remap_object_materials_to_toon(
    obj: bpy.types.Object,
    name_prefix: str = "AssetToon",
    override_color: str | Iterable[float] | None = None,
    tint: str | Iterable[float] = "#FFEED6",
    tint_mix: float = 0.14,
    shadow_tint: float | tuple[float, float, float] = (0.44, 0.40, 0.62),
    rim_strength: float = 0.16,
    normal_strength: float = 0.30,
    outline_thickness: float = 0.004,
) -> bpy.types.Object:
    """Strip/replace built-in PBR materials on an imported mesh with 3-band toon shading + thin outline."""
    if obj.type != "MESH":
        return obj

    outline_mat = get_outline_material()
    if len(obj.data.materials) == 0:
        col_val = override_color if override_color is not None else "#C29B6B"
        obj.data.materials.append(
            make_toon_material(
                f"{name_prefix}_Mat",
                col_val,
                shadow_tint=shadow_tint,
                rim_strength=rim_strength,
            )
        )
    else:
        for idx, src_mat in enumerate(list(obj.data.materials)):
            if src_mat == outline_mat:
                continue
            mat_key = src_mat.name if src_mat is not None else f"slot_{idx}"
            if mat_key.startswith(f"{name_prefix}_"):
                continue

            if override_color is not None:
                toon_mat = make_toon_material(
                    f"{name_prefix}_{mat_key}_Toon",
                    override_color,
                    shadow_tint=shadow_tint,
                    rim_strength=rim_strength,
                )
            else:
                color_img, rgba, normal_img = _extract_source_albedo_and_normal(src_mat)
                if color_img is not None:
                    toon_mat = make_toon_texture_material(
                        f"{name_prefix}_{mat_key}_ToonTex",
                        color_map=color_img,
                        normal_map=normal_img,
                        normal_strength=normal_strength,
                        tint=tint,
                        tint_mix=tint_mix,
                        shadow_tint=shadow_tint,
                        rim_strength=rim_strength,
                    )
                else:
                    toon_mat = make_toon_material(
                        f"{name_prefix}_{mat_key}_Toon",
                        rgba,
                        shadow_tint=shadow_tint,
                        rim_strength=rim_strength,
                    )
            obj.data.materials[idx] = toon_mat

    if outline_thickness > 0.0 and "ToonOutline" not in obj.modifiers:
        add_inverted_hull_outline(obj, thickness=outline_thickness, outline_mat=outline_mat)
    return obj
