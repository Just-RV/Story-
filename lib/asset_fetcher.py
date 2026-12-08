"""Automated CC0 asset fetching, local caching, and Blender toon-import pipeline.

Supports three verified CC0/Royalty-Free asset sources (no Sketchfab):
1. Poly Haven (https://api.polyhaven.com/) -- HDRIs, PBR textures, and .blend models.
2. ambientCG (https://ambientcg.com/api/v2/) -- PBR texture sets as .zip archives.
3. KayKit (https://kaylousberg.itch.io/ & GitHub KayKit-Game-Assets) -- stylized low-poly props.

All downloaded assets are cached locally under assets/<source>/<asset_id>/ so
repeat renders skip network requests, and tracked via a single scene_assets.json
manifest per scene/video.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLYHAVEN_DIR = PROJECT_ROOT / "assets" / "polyhaven"
DEFAULT_AMBIENTCG_DIR = PROJECT_ROOT / "assets" / "ambientcg"
DEFAULT_KAYKIT_DIR = PROJECT_ROOT / "assets" / "kaykit"

HTTP_HEADERS = {
    "User-Agent": "BlenderShortsPipeline/1.0 (CC0 Automated Scene Fetcher)",
    "Accept": "application/json, */*",
}


# ---------------------------------------------------------------------------
# Generic HTTP & Cache Utilities
# ---------------------------------------------------------------------------


def _http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_json(url: str, timeout: int = 30) -> Any:
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))


def _download_file(url: str, dest_path: str | Path, timeout: int = 120) -> Path:
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=65536)
    os.replace(tmp_path, dest)
    return dest


def _read_meta(meta_path: Path) -> dict | None:
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_meta(meta_path: Path, data: dict) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _all_paths_exist(asset_dir: Path, rel_paths: list[str]) -> bool:
    if not rel_paths:
        return False
    for rel in rel_paths:
        p = asset_dir / rel
        if not p.is_file() or p.stat().st_size <= 0:
            return False
    return True


def _resolve_stored_paths(asset_dir: Path, rel_map: dict[str, str]) -> dict[str, str]:
    return {k: str((asset_dir / rel).resolve()) for k, rel in rel_map.items()}


# ---------------------------------------------------------------------------
# 1. Poly Haven API
# ---------------------------------------------------------------------------


def list_polyhaven_assets(asset_type: str = "models", categories: str | None = None) -> dict:
    """List assets from Poly Haven (`hdris`, `textures`, or `models`)."""
    url = f"https://api.polyhaven.com/assets?t={urllib.parse.quote(asset_type)}"
    if categories:
        url += f"&c={urllib.parse.quote(categories)}"
    return _http_get_json(url)


def get_polyhaven_files(asset_id: str) -> dict:
    """Fetch download file manifest for a Poly Haven asset_id."""
    return _http_get_json(f"https://api.polyhaven.com/files/{urllib.parse.quote(asset_id)}")


def fetch_polyhaven_asset(
    asset_id: str,
    resolution: str = "2k",
    format: str = "blend",
    cache_dir: str | Path = DEFAULT_POLYHAVEN_DIR,
) -> dict:
    """Download and cache a Poly Haven asset under assets/polyhaven/<asset_id>/.

    Supports:
    - format="blend" / "gltf" / "fbx": downloads model/material file + all `include` textures.
    - format="hdr" / "hdri" / "exr": downloads environment HDRI file.
    - format="textures" / "jpg" / "png": downloads Diffuse, nor_gl, Rough (+ Displacement if present).
    """
    cache_root = Path(cache_dir)
    asset_dir = cache_root / asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    fmt_norm = format.lower().strip()
    cache_key = f"{resolution.lower()}:{fmt_norm}"
    meta_path = asset_dir / "asset_meta.json"
    existing_meta = _read_meta(meta_path)
    if existing_meta and cache_key in existing_meta.get("variants", {}):
        variant = existing_meta["variants"][cache_key]
        rel_files = list(variant.get("rel_files", {}).values())
        if _all_paths_exist(asset_dir, rel_files):
            print(f"[cache hit] polyhaven/{asset_id} ({cache_key})")
            return {
                "source": "polyhaven",
                "asset_id": asset_id,
                "resolution": resolution,
                "format": format,
                "license": existing_meta.get("license", "CC0"),
                "cache_dir": str(asset_dir.resolve()),
                "primary_file": str((asset_dir / variant["primary_rel"]).resolve()),
                "files": _resolve_stored_paths(asset_dir, variant["rel_files"]),
                "cached": True,
            }

    print(f"[download] polyhaven/{asset_id} ({cache_key})...")
    files_json = get_polyhaven_files(asset_id)

    rel_files: dict[str, str] = {}
    primary_rel = ""

    if fmt_norm in ("hdr", "hdri", "exr"):
        hdri_block = files_json.get("hdri", {})
        res_block = hdri_block.get(resolution) or next(iter(hdri_block.values()), {})
        ext = "exr" if fmt_norm == "exr" and "exr" in res_block else ("hdr" if "hdr" in res_block else next(iter(res_block.keys())))
        entry = res_block[ext]
        filename = posixpath.basename(urllib.parse.urlparse(entry["url"]).path)
        _download_file(entry["url"], asset_dir / filename)
        rel_files["hdri"] = filename
        primary_rel = filename

    elif fmt_norm in ("textures", "pbr", "jpg", "png"):
        ext_pref = "png" if fmt_norm == "png" else "jpg"
        for map_key, role in [("Diffuse", "color"), ("nor_gl", "normal"), ("Rough", "roughness"), ("Displacement", "displacement"), ("AO", "ao")]:
            map_block = files_json.get(map_key)
            if not isinstance(map_block, dict):
                continue
            res_block = map_block.get(resolution) or map_block.get("2k") or map_block.get("1k")
            if not isinstance(res_block, dict):
                continue
            ext = ext_pref if ext_pref in res_block else ("jpg" if "jpg" in res_block else ("png" if "png" in res_block else next(iter(res_block.keys()))))
            entry = res_block[ext]
            rel_name = f"textures/{posixpath.basename(urllib.parse.urlparse(entry['url']).path)}"
            _download_file(entry["url"], asset_dir / rel_name)
            rel_files[role] = rel_name
        primary_rel = rel_files.get("color") or next(iter(rel_files.values()), "")

    else:
        fmt_block = files_json.get(fmt_norm)
        if not isinstance(fmt_block, dict):
            raise KeyError(f"Poly Haven asset {asset_id!r} has no format {format!r}. Available: {list(files_json.keys())}")
        res_block = fmt_block.get(resolution) or fmt_block.get("2k") or fmt_block.get("1k") or next(iter(fmt_block.values()))
        inner_key = fmt_norm if fmt_norm in res_block else next(iter(res_block.keys()))
        entry = res_block[inner_key]
        filename = posixpath.basename(urllib.parse.urlparse(entry["url"]).path)
        _download_file(entry["url"], asset_dir / filename)
        rel_files["main"] = filename
        primary_rel = filename

        for inc_rel, inc_info in entry.get("include", {}).items():
            clean_rel = inc_rel.lstrip("/\\").replace("\\", "/")
            _download_file(inc_info["url"], asset_dir / clean_rel)
            rel_files[f"include:{clean_rel}"] = clean_rel

    meta = existing_meta or {
        "source": "polyhaven",
        "asset_id": asset_id,
        "license": "CC0",
        "api_url": f"https://api.polyhaven.com/files/{asset_id}",
        "variants": {},
    }
    meta.setdefault("variants", {})[cache_key] = {
        "resolution": resolution,
        "format": format,
        "primary_rel": primary_rel,
        "rel_files": rel_files,
    }
    _write_meta(meta_path, meta)

    return {
        "source": "polyhaven",
        "asset_id": asset_id,
        "resolution": resolution,
        "format": format,
        "license": "CC0",
        "cache_dir": str(asset_dir.resolve()),
        "primary_file": str((asset_dir / primary_rel).resolve()) if primary_rel else "",
        "files": _resolve_stored_paths(asset_dir, rel_files),
        "cached": False,
    }


# ---------------------------------------------------------------------------
# 2. ambientCG API v2
# ---------------------------------------------------------------------------


def search_ambientcg(query: str, asset_type: str = "Material", limit: int = 10) -> list[dict]:
    """Search CC0 materials/assets on ambientCG API v2."""
    q = urllib.parse.quote(query)
    t = urllib.parse.quote(asset_type)
    data = _http_get_json(f"https://ambientcg.com/api/v2/full_json?type={t}&q={q}&limit={int(limit)}&include=downloadData")
    results = []
    for asset in data.get("foundAssets", []):
        zips = (
            asset.get("downloadFolders", {})
            .get("default", {})
            .get("downloadFiletypeCategories", {})
            .get("zip", {})
            .get("downloads", [])
        )
        results.append(
            {
                "asset_id": asset.get("assetId"),
                "category": asset.get("displayCategory"),
                "tags": asset.get("tags", []),
                "resolutions": [d.get("attribute") for d in zips],
            }
        )
    return results


def _classify_ambientcg_map(filename: str) -> str | None:
    low = filename.lower()
    if "_color." in low or "_albedo." in low:
        return "color"
    if "_normalgl." in low:
        return "normal"
    if "_roughness." in low:
        return "roughness"
    if "_metalness." in low or "_metallic." in low:
        return "metalness"
    if "_displacement." in low:
        return "displacement"
    if "_ambientocclusion." in low or "_ao." in low:
        return "ao"
    return None


def fetch_ambientcg_material(
    asset_id: str,
    resolution: str = "2K-JPG",
    cache_dir: str | Path = DEFAULT_AMBIENTCG_DIR,
) -> dict:
    """Download, extract, and cache a CC0 ambientCG PBR material under assets/ambientcg/<asset_id>/."""
    cache_root = Path(cache_dir)
    asset_dir = cache_root / asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    meta_path = asset_dir / "asset_meta.json"
    existing_meta = _read_meta(meta_path)
    if existing_meta and resolution in existing_meta.get("variants", {}):
        variant = existing_meta["variants"][resolution]
        rel_files = list(variant.get("rel_files", {}).values())
        if _all_paths_exist(asset_dir, rel_files):
            print(f"[cache hit] ambientcg/{asset_id} ({resolution})")
            return {
                "source": "ambientcg",
                "asset_id": asset_id,
                "resolution": resolution,
                "license": existing_meta.get("license", "CC0"),
                "cache_dir": str(asset_dir.resolve()),
                "primary_file": str((asset_dir / variant["primary_rel"]).resolve()),
                "files": _resolve_stored_paths(asset_dir, variant["rel_files"]),
                "cached": True,
            }

    print(f"[download] ambientcg/{asset_id} ({resolution})...")
    api_data = _http_get_json(f"https://ambientcg.com/api/v2/full_json?id={urllib.parse.quote(asset_id)}&include=downloadData")
    found = api_data.get("foundAssets", [])
    if not found:
        raise KeyError(f"ambientCG asset {asset_id!r} not found.")

    zips = (
        found[0]
        .get("downloadFolders", {})
        .get("default", {})
        .get("downloadFiletypeCategories", {})
        .get("zip", {})
        .get("downloads", [])
    )
    chosen = next((d for d in zips if d.get("attribute", "").lower() == resolution.lower()), None)
    if chosen is None and zips:
        chosen = zips[0]
        resolution = chosen.get("attribute", resolution)
    if chosen is None:
        raise RuntimeError(f"No zip download found for ambientCG asset {asset_id!r}")

    dl_url = chosen.get("downloadLink") or chosen.get("rawLink")
    zip_path = asset_dir / f"{asset_id}_{resolution}.zip"
    _download_file(dl_url, zip_path)

    sub_dir = asset_dir / resolution
    sub_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(sub_dir)
    zip_path.unlink(missing_ok=True)

    rel_files: dict[str, str] = {}
    for p in sorted(sub_dir.iterdir()):
        if not p.is_file():
            continue
        role = _classify_ambientcg_map(p.name)
        rel = f"{resolution}/{p.name}"
        if role:
            rel_files[role] = rel
        else:
            rel_files[f"extra:{p.name}"] = rel

    primary_rel = rel_files.get("color") or next(iter(rel_files.values()), "")
    meta = existing_meta or {
        "source": "ambientcg",
        "asset_id": asset_id,
        "license": "CC0",
        "api_url": f"https://ambientcg.com/view?id={asset_id}",
        "variants": {},
    }
    meta.setdefault("variants", {})[resolution] = {
        "resolution": resolution,
        "primary_rel": primary_rel,
        "rel_files": rel_files,
    }
    _write_meta(meta_path, meta)

    return {
        "source": "ambientcg",
        "asset_id": asset_id,
        "resolution": resolution,
        "license": "CC0",
        "cache_dir": str(asset_dir.resolve()),
        "primary_file": str((asset_dir / primary_rel).resolve()) if primary_rel else "",
        "files": _resolve_stored_paths(asset_dir, rel_files),
        "cached": False,
    }


# ---------------------------------------------------------------------------
# 3. KayKit (CC0 Low-Poly Packs: local itch.io extract OR GitHub KayKit-Game-Assets)
# ---------------------------------------------------------------------------


def list_kaykit_github_files(pack_name: str, extensions: tuple[str, ...] = (".glb", ".gltf", ".fbx")) -> list[str]:
    """List mesh file paths in an official KayKit-Game-Assets GitHub pack."""
    tree_url = f"https://api.github.com/repos/KayKit-Game-Assets/{urllib.parse.quote(pack_name)}/git/trees/main?recursive=1"
    tree = _http_get_json(tree_url).get("tree", [])
    return [x["path"] for x in tree if x["path"].lower().endswith(extensions)]


def _download_kaykit_raw(pack_name: str, rel_path: str, dest: Path) -> Path:
    encoded = "/".join(urllib.parse.quote(part) for part in rel_path.split("/"))
    url = f"https://raw.githubusercontent.com/KayKit-Game-Assets/{urllib.parse.quote(pack_name)}/main/{encoded}"
    return _download_file(url, dest)


def fetch_kaykit_asset(
    pack_name: str,
    rel_paths: str | list[str],
    cache_dir: str | Path = DEFAULT_KAYKIT_DIR,
) -> dict:
    """Cache KayKit CC0 stylized props under assets/kaykit/<pack_name>/.

    Checks local cache (or manually unpacked kaylousberg.itch.io pack) first;
    otherwise fetches requested .glb/.gltf/.fbx files + any referenced .gltf
    buffer/texture URIs + LICENSE.txt from KayKit-Game-Assets on GitHub.
    """
    if isinstance(rel_paths, str):
        targets = [rel_paths]
    else:
        targets = list(rel_paths)

    cache_root = Path(cache_dir)
    pack_dir = cache_root / pack_name
    pack_dir.mkdir(parents=True, exist_ok=True)

    meta_path = pack_dir / "asset_meta.json"
    existing_meta = _read_meta(meta_path)
    key = hashlib.sha1("|".join(sorted(targets)).encode("utf-8")).hexdigest()[:12]

    # Check both recorded metadata AND manually-placed local files under assets/kaykit/<pack_name>/
    if existing_meta and key in existing_meta.get("subsets", {}):
        subset = existing_meta["subsets"][key]
        if _all_paths_exist(pack_dir, list(subset.get("rel_files", {}).values())):
            print(f"[cache hit] kaykit/{pack_name} ({len(targets)} mesh(es))")
            return {
                "source": "kaykit",
                "asset_id": pack_name,
                "meshes": targets,
                "license": existing_meta.get("license", "CC0"),
                "cache_dir": str(pack_dir.resolve()),
                "files": _resolve_stored_paths(pack_dir, subset["rel_files"]),
                "mesh_paths": [str((pack_dir / t).resolve()) for t in targets],
                "cached": True,
            }

    if _all_paths_exist(pack_dir, targets):
        print(f"[cache hit] kaykit/{pack_name} (local folder, {len(targets)} mesh(es))")
        rel_files = {posixpath.basename(t): t for t in targets}
        return {
            "source": "kaykit",
            "asset_id": pack_name,
            "meshes": targets,
            "license": "CC0",
            "cache_dir": str(pack_dir.resolve()),
            "files": _resolve_stored_paths(pack_dir, rel_files),
            "mesh_paths": [str((pack_dir / t).resolve()) for t in targets],
            "cached": True,
        }

    print(f"[download] kaykit/{pack_name} ({len(targets)} mesh(es))...")
    rel_files: dict[str, str] = {}

    # Fetch LICENSE.txt for local provenance verification
    try:
        _download_kaykit_raw(pack_name, "LICENSE.txt", pack_dir / "LICENSE.txt")
        rel_files["license"] = "LICENSE.txt"
    except Exception:
        pass

    for rel in targets:
        clean_rel = rel.lstrip("/\\").replace("\\", "/")
        local_mesh = pack_dir / clean_rel
        _download_kaykit_raw(pack_name, clean_rel, local_mesh)
        rel_files[posixpath.basename(clean_rel)] = clean_rel

        # If .gltf references sibling .bin buffers or image textures, fetch them automatically
        if clean_rel.lower().endswith(".gltf"):
            try:
                gltf_doc = json.loads(local_mesh.read_text(encoding="utf-8"))
                parent_rel = posixpath.dirname(clean_rel)
                for bucket in ("buffers", "images"):
                    for item in gltf_doc.get(bucket, []):
                        uri = item.get("uri", "")
                        if not uri or uri.startswith("data:"):
                            continue
                        dep_rel = posixpath.normpath(posixpath.join(parent_rel, uri)).replace("\\", "/")
                        _download_kaykit_raw(pack_name, dep_rel, pack_dir / dep_rel)
                        rel_files[f"dep:{dep_rel}"] = dep_rel
            except Exception as exc:
                print(f"[warn] could not parse glTF dependencies for {clean_rel}: {exc}")

    meta = existing_meta or {
        "source": "kaykit",
        "asset_id": pack_name,
        "license": "CC0",
        "source_url": f"https://github.com/KayKit-Game-Assets/{pack_name}",
        "subsets": {},
    }
    meta.setdefault("subsets", {})[key] = {"meshes": targets, "rel_files": rel_files}
    _write_meta(meta_path, meta)

    return {
        "source": "kaykit",
        "asset_id": pack_name,
        "meshes": targets,
        "license": "CC0",
        "cache_dir": str(pack_dir.resolve()),
        "files": _resolve_stored_paths(pack_dir, rel_files),
        "mesh_paths": [str((pack_dir / t).resolve()) for t in targets],
        "cached": False,
    }


# ---------------------------------------------------------------------------
# 4. Single Scene Asset Manifest (`scene_assets.json`)
# ---------------------------------------------------------------------------


def resolve_scene_manifest(
    manifest_path: str | Path,
    write_resolved_path: str | Path | None = None,
) -> dict[str, dict]:
    """Read a scene_assets.json manifest, ensure every asset is cached locally, and return resolved paths."""
    mpath = Path(manifest_path)
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    assets_spec = doc.get("assets", {})
    resolved: dict[str, dict] = {}

    for slot, cfg in assets_spec.items():
        source = str(cfg.get("source", "")).lower().strip()
        asset_id = str(cfg.get("asset_id", ""))
        if source == "polyhaven":
            info = fetch_polyhaven_asset(
                asset_id=asset_id,
                resolution=str(cfg.get("resolution", "2k")),
                format=str(cfg.get("format", "blend")),
            )
            info["role"] = slot
            info["notes"] = cfg.get("notes", "")
            resolved[slot] = info
        elif source == "ambientcg":
            info = fetch_ambientcg_material(
                asset_id=asset_id,
                resolution=str(cfg.get("resolution", "2K-JPG")),
            )
            info["role"] = slot
            info["notes"] = cfg.get("notes", "")
            resolved[slot] = info
        elif source == "kaykit":
            meshes = cfg.get("meshes") or ([cfg["mesh"]] if "mesh" in cfg else [])
            info = fetch_kaykit_asset(pack_name=asset_id, rel_paths=meshes)
            info["role"] = slot
            info["notes"] = cfg.get("notes", "")
            resolved[slot] = info
        else:
            # Procedural fallback slot (e.g. hero steam locomotive when no CC0 model fits period)
            resolved[slot] = {
                "source": source or "procedural_toon",
                "asset_id": asset_id or slot,
                "license": cfg.get("license", "Procedural (CC0-compatible)"),
                "role": slot,
                "notes": cfg.get("notes", ""),
                "files": {},
                "cached": True,
            }

    if write_resolved_path is not None:
        out = dict(doc)
        out["resolved_assets"] = resolved
        out_path = Path(write_resolved_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    return resolved


# ---------------------------------------------------------------------------
# 5. Blender Import, Bounds Alignment, and Toon Remapping
# ---------------------------------------------------------------------------


def _bake_world_transforms_and_collect_meshes(
    imported_objs: list[Any],
    target_collection: Any,
    name_prefix: str,
) -> list[Any]:
    """Unparent imported hierarchies while baking world transforms and keeping only MESH objects."""
    import bpy

    for obj in imported_objs:
        if obj.name not in target_collection.objects:
            target_collection.objects.link(obj)
    bpy.context.view_layer.update()

    mesh_objs = []
    helper_objs = []
    for obj in imported_objs:
        if obj.type == "MESH":
            mesh_objs.append(obj)
        else:
            helper_objs.append(obj)

    for idx, obj in enumerate(mesh_objs):
        world_mat = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world_mat
        if len(mesh_objs) == 1:
            obj.name = name_prefix
        else:
            obj.name = f"{name_prefix}_{idx}"

        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        target_collection.objects.link(obj)

    for helper in helper_objs:
        bpy.data.objects.remove(helper, do_unlink=True)

    return mesh_objs


def normalize_and_place_group(
    mesh_objs: list[Any],
    location: tuple[float, float, float],
    target_height: float | None = None,
    target_max_dim: float | None = None,
    rotation_z_deg: float = 0.0,
) -> tuple[float, float, float]:
    """Normalize a group of mesh objects so their bottom-center rests at `location`."""
    import math
    import bpy
    from mathutils import Euler, Matrix, Vector

    if not mesh_objs:
        return (0.0, 0.0, 0.0)

    bpy.context.view_layer.update()
    pts = []
    for obj in mesh_objs:
        mat = obj.matrix_world
        for corner in obj.bound_box:
            pts.append(mat @ Vector(corner))

    min_v = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    max_v = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    dims = max_v - min_v
    bottom_center = Vector(((min_v.x + max_v.x) * 0.5, (min_v.y + max_v.y) * 0.5, min_v.z))

    scale_factor = 1.0
    if target_height and dims.z > 1e-5:
        scale_factor = float(target_height) / dims.z
    elif target_max_dim and max(dims.x, dims.y, dims.z) > 1e-5:
        scale_factor = float(target_max_dim) / max(dims.x, dims.y, dims.z)

    xform = (
        Matrix.Translation(Vector(location))
        @ Euler((0.0, 0.0, math.radians(rotation_z_deg)), "XYZ").to_matrix().to_4x4()
        @ Matrix.Scale(scale_factor, 4)
        @ Matrix.Translation(-bottom_center)
    )
    for obj in mesh_objs:
        obj.matrix_world = xform @ obj.matrix_world
    bpy.context.view_layer.update()

    return (dims.x * scale_factor, dims.y * scale_factor, dims.z * scale_factor)


def import_polyhaven_blend_asset(
    blend_path: str | Path,
    target_collection: Any,
    name_prefix: str = "PolyHavenProp",
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    target_height: float | None = None,
    target_max_dim: float | None = None,
    rotation_z_deg: float = 0.0,
    toon_remap: bool = True,
    outline_thickness: float = 0.004,
    tint: str = "#FFEBD0",
    tint_mix: float = 0.16,
    override_color: str | None = None,
) -> list[Any]:
    """Append mesh objects from a cached Poly Haven .blend file, remap to toon, and place cleanly."""
    import bpy
    from lib.toon import remap_object_materials_to_toon

    before_objs = set(bpy.data.objects)
    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        data_to.objects = [name for name in data_from.objects]

    new_objs = [o for o in data_to.objects if o is not None and o not in before_objs]
    for obj in new_objs:
        if obj.type == "MESH" and obj.name not in bpy.context.scene.collection.objects:
            target_collection.objects.link(obj)

    meshes = _bake_world_transforms_and_collect_meshes(new_objs, target_collection, name_prefix)
    normalize_and_place_group(
        meshes,
        location=location,
        target_height=target_height,
        target_max_dim=target_max_dim,
        rotation_z_deg=rotation_z_deg,
    )
    if toon_remap:
        for m in meshes:
            remap_object_materials_to_toon(
                m,
                name_prefix=name_prefix,
                override_color=override_color,
                tint=tint,
                tint_mix=tint_mix,
                outline_thickness=outline_thickness,
            )
    return meshes


def import_mesh_prop(
    mesh_path: str | Path,
    target_collection: Any,
    name_prefix: str = "StylizedProp",
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    target_height: float | None = None,
    target_max_dim: float | None = None,
    rotation_z_deg: float = 0.0,
    toon_remap: bool = True,
    outline_thickness: float = 0.004,
    tint: str = "#FFF2DE",
    tint_mix: float = 0.12,
    override_color: str | None = None,
) -> list[Any]:
    """Import a cached KayKit/local .glb/.gltf/.fbx/.obj prop, replace PBR materials with toon, and place."""
    import bpy
    from lib.toon import remap_object_materials_to_toon

    p = Path(mesh_path)
    ext = p.suffix.lower()
    before_objs = set(bpy.data.objects)

    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(p))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(p))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(p))
    else:
        raise ValueError(f"Unsupported mesh extension {ext!r} for {p}")

    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    meshes = _bake_world_transforms_and_collect_meshes(new_objs, target_collection, name_prefix)
    normalize_and_place_group(
        meshes,
        location=location,
        target_height=target_height,
        target_max_dim=target_max_dim,
        rotation_z_deg=rotation_z_deg,
    )
    if toon_remap:
        for m in meshes:
            remap_object_materials_to_toon(
                m,
                name_prefix=name_prefix,
                override_color=override_color,
                tint=tint,
                tint_mix=tint_mix,
                outline_thickness=outline_thickness,
            )
    return meshes


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve and cache CC0 Poly Haven / ambientCG / KayKit scene assets.")
    parser.add_argument("--manifest", type=str, default="", help="Path to scene_assets.json manifest to resolve.")
    parser.add_argument("--write-resolved", type=str, default="", help="Optional output path for resolved manifest JSON.")
    parser.add_argument("--polyhaven", type=str, default="", help="Fetch single Poly Haven asset_id.")
    parser.add_argument("--res", type=str, default="2k", help="Resolution for Poly Haven or ambientCG.")
    parser.add_argument("--fmt", type=str, default="blend", help="Format for Poly Haven asset.")
    parser.add_argument("--ambientcg", type=str, default="", help="Fetch single ambientCG asset_id.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_cli()
    if args.manifest:
        out_res = resolve_scene_manifest(args.manifest, write_resolved_path=args.write_resolved or None)
        print(json.dumps({k: {"source": v["source"], "asset_id": v["asset_id"], "license": v.get("license"), "cached": v.get("cached")} for k, v in out_res.items()}, indent=2))
    elif args.polyhaven:
        print(json.dumps(fetch_polyhaven_asset(args.polyhaven, resolution=args.res, format=args.fmt), indent=2))
    elif args.ambientcg:
        print(json.dumps(fetch_ambientcg_material(args.ambientcg, resolution=args.res), indent=2))
    else:
        print("Pass --manifest <path>, --polyhaven <id>, or --ambientcg <id>.")
