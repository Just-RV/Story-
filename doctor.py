"""Environment and Blender GPU verification script for the Shorts pipeline."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"


def run_cmd(cmd: list[str], timeout: int = 120) -> tuple[int, str, str]:
    """Run a command and return (returncode, stdout, stderr)."""
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def print_status(ok: bool, label: str, detail: str) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {label}: {detail}")


def check_python() -> bool:
    ver = sys.version_info
    ok = (ver.major, ver.minor) >= (3, 11)
    in_venv = Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
    detail = f"{ver.major}.{ver.minor}.{ver.micro} ({sys.executable})"
    if not in_venv:
        detail += " [WARNING: not running inside .venv]"
    print_status(ok and in_venv, "Python (.venv >= 3.11)", detail)
    return ok and in_venv


def check_cli_version(label: str, cmd: list[str], first_line_only: bool = True) -> bool:
    try:
        rc, out, err = run_cmd(cmd, timeout=30)
    except FileNotFoundError as exc:
        print_status(False, label, f"Executable not found: {exc}")
        return False
    except Exception as exc:
        print_status(False, label, str(exc))
        return False

    combined = out or err
    if first_line_only and combined:
        combined = combined.splitlines()[0]
    ok = rc == 0 and bool(combined)
    print_status(ok, label, combined or f"exit code {rc}")
    return ok


def check_nvidia_smi(expected_gpu: str) -> bool:
    try:
        rc, out, err = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            timeout=20,
        )
    except FileNotFoundError:
        print_status(False, "NVIDIA GPU (nvidia-smi)", "nvidia-smi not found")
        return False

    if rc != 0 or not out:
        print_status(False, "NVIDIA GPU (nvidia-smi)", err or f"exit code {rc}")
        return False

    ok = "rtx 4050" in out.lower() or expected_gpu.lower() in out.lower()
    print_status(ok, "NVIDIA GPU (nvidia-smi)", out.splitlines()[0])
    return ok


def check_python_packages() -> bool:
    packages = [
        ("edge_tts", "edge-tts"),
        ("faster_whisper", "faster-whisper"),
        ("numpy", "numpy"),
        ("PIL", "Pillow"),
    ]
    all_ok = True
    for mod_name, pkg_label in packages:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print_status(True, f"Package {pkg_label}", str(ver))
        except Exception as exc:
            print_status(False, f"Package {pkg_label}", repr(exc))
            all_ok = False
    return all_ok


def check_blender_eevee_render(config: dict) -> bool:
    blender_path = config["blender_path"]
    engine = config.get("engine", "BLENDER_EEVEE")
    preview_cfg = config.get("preview", {})
    res_x, res_y = preview_cfg.get("resolution", [540, 960])
    samples = int(preview_cfg.get("samples", 16))
    build_dir = ROOT / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    test_png = build_dir / "doctor_test.png"
    if test_png.exists():
        test_png.unlink()

    expr = (
        "import json, time, bpy, gpu\n"
        f"engine = {engine!r}\n"
        f"out_png = {str(test_png)!r}\n"
        f"res_x, res_y, samples = {int(res_x)}, {int(res_y)}, {int(samples)}\n"
        "available = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]\n"
        "gpu.init()\n"
        "gpu_info = {\n"
        "    'vendor': gpu.platform.vendor_get(),\n"
        "    'renderer': gpu.platform.renderer_get(),\n"
        "    'version': gpu.platform.version_get(),\n"
        "    'device_type': gpu.platform.device_type_get(),\n"
        "    'backend': gpu.platform.backend_type_get(),\n"
        "}\n"
        "scene = bpy.context.scene\n"
        "scene.render.engine = engine\n"
        "scene.render.resolution_x = res_x\n"
        "scene.render.resolution_y = res_y\n"
        "scene.render.resolution_percentage = 100\n"
        "if hasattr(scene, 'eevee') and hasattr(scene.eevee, 'taa_render_samples'):\n"
        "    scene.eevee.taa_render_samples = samples\n"
        "scene.render.filepath = out_png\n"
        "scene.render.image_settings.file_format = 'PNG'\n"
        "t0 = time.perf_counter()\n"
        "bpy.ops.render.render(write_still=True)\n"
        "render_sec = time.perf_counter() - t0\n"
        "print('DOCTOR_JSON:' + json.dumps({\n"
        "    'available_engines': available,\n"
        "    'active_engine': scene.render.engine,\n"
        "    'gpu': gpu_info,\n"
        "    'render_sec': round(render_sec, 3),\n"
        "}))\n"
    )

    t_wall0 = time.perf_counter()
    rc, out, err = run_cmd(
        [blender_path, "--factory-startup", "-b", "--python-expr", expr],
        timeout=180,
    )
    wall_sec = time.perf_counter() - t_wall0

    payload = None
    for line in out.splitlines():
        if line.startswith("DOCTOR_JSON:"):
            payload = json.loads(line.split("DOCTOR_JSON:", 1)[1])
            break

    if rc != 0 or payload is None or not test_png.exists() or test_png.stat().st_size == 0:
        detail = f"rc={rc}; stdout={out[-400:]}; stderr={err[-400:]}"
        print_status(False, "Blender Headless EEVEE Render", detail)
        return False

    gpu_renderer = payload["gpu"]["renderer"]
    gpu_backend = payload["gpu"]["backend"]
    using_nvidia = "nvidia" in payload["gpu"]["vendor"].lower() and "4050" in gpu_renderer.lower()
    detail = (
        f"engine={payload['active_engine']} (available={payload['available_engines']}), "
        f"GPU={gpu_renderer} [{gpu_backend}], "
        f"render={payload['render_sec']:.3f}s/frame ({res_x}x{res_y} @ {samples} samples), "
        f"wall={wall_sec:.3f}s, output={test_png.name} ({test_png.stat().st_size} bytes)"
    )
    print_status(using_nvidia, "Blender Headless EEVEE Render", detail)
    return using_nvidia


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify tools, Python packages, and Blender RTX EEVEE rendering.")
    parser.add_argument("--skip-render", action="store_true", help="Skip the 1-frame headless Blender render test.")
    args = parser.parse_args()

    if not CONFIG_PATH.exists():
        print_status(False, "config.json", f"Missing {CONFIG_PATH}")
        return 1

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    blender_path = config.get("blender_path", "")
    ffmpeg_path = config.get("ffmpeg_path", "ffmpeg")
    expected_gpu = config.get("render_device", "RTX 4050")

    print("=== Pipeline Doctor ===")
    print(f"Project root: {ROOT}")
    print(f"Config path : {CONFIG_PATH}")

    checks = [
        check_python(),
        check_cli_version("Git", ["git", "--version"]),
        check_cli_version("FFmpeg", [ffmpeg_path, "-version"]),
        check_cli_version("Blender", [blender_path, "--factory-startup", "-b", "--version"]),
        check_nvidia_smi(expected_gpu),
        check_python_packages(),
    ]

    if not args.skip_render:
        checks.append(check_blender_eevee_render(config))

    passed = all(checks)
    print("=======================")
    print("RESULT: ALL CHECKS PASSED" if passed else "RESULT: SOME CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
