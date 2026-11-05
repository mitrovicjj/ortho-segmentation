"""Zajedničke funkcije: hashevi, JSON, informacije o okruženju, učitavanje ulaza po manifestu.

Samo standardna biblioteka + numpy (+ onnxruntime ako je instaliran), jer se koristi i na SPARC-u.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import endian

INPUTS_MANIFEST = "manifest.json"
OUTPUTS_MANIFEST = "outputs_manifest.json"
INPUT_FORMATS = ("npy", "raw", "raw-naive")   # raw-naive = namjerna greška, samo za demonstraciju


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _cpu_model() -> str | None:
    txt = _read_text("/proc/cpuinfo")
    if txt:
        for line in txt.splitlines():
            key = line.split(":", 1)[0].strip().lower()
            if key in ("model name", "cpu"):                 # x86: "model name", SPARC: "cpu"
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _lscpu() -> str | None:
    if not shutil.which("lscpu"):
        return None
    try:
        return subprocess.run(["lscpu"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def env_info() -> dict:
    """Sve što treba da uz rezultat stoji: verzije, arhitektura, redoslijed bajtova, procesor."""
    info = {
        "created_utc": utc_now(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
        "numpy": np.__version__,
        "cpu_model": _cpu_model(),
        "os_cpu_count": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpufreq_governor": _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "lscpu": _lscpu(),
    }
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
        info["ort_providers"] = ort.get_available_providers()
    except ImportError:
        info["onnxruntime"] = None
    return info


def model_info(model_path, onnx_report=None) -> dict:
    """Hash modela; ako je dat onnx_report.json iz notebooka, provjerava da je to isti, verifikovan fajl."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"nema modela: {model_path}")
    info = {"model_file": model_path.name, "model_sha256": sha256_file(model_path)}
    if onnx_report:
        rep = read_json(onnx_report)
        entry = rep.get("files", {}).get(model_path.name)
        if entry is None:
            raise ValueError(f"{onnx_report} ne sadrži zapis za {model_path.name}")
        if entry.get("sha256") != info["model_sha256"]:
            raise ValueError(f"hash modela se ne poklapa sa {onnx_report}: fajl nije onaj koji je verifikovan u notebooku")
        if not entry.get("ok"):
            raise ValueError(f"{model_path.name} nije prošao verifikaciju u notebooku: {entry}")
        info.update(onnx_report_sha256=sha256_file(onnx_report), training_seed=rep.get("seed"),
                    dataset_hash=rep.get("dataset_hash"), opset=rep.get("opset"))
    return info


def load_inputs_manifest(inputs_dir) -> tuple[dict, str]:
    """Vraća (manifest, sha256 manifesta). Hash manifesta identifikuje tačan skup ulaza."""
    p = Path(inputs_dir) / INPUTS_MANIFEST
    if not p.is_file():
        raise FileNotFoundError(f"nema {p}; pokreni prvo: python -m zadatak_b.prepare_inputs")
    return read_json(p), sha256_file(p)


def load_input(inputs_dir, item: dict, fmt: str = "npy", verify_hash: bool = True) -> np.ndarray:
    """Učitava jedan ulaz po zapisu iz manifesta i vraća ga u NATIVNOM redoslijedu (osim za raw-naive)."""
    inputs_dir = Path(inputs_dir)
    if fmt not in INPUT_FORMATS:
        raise ValueError(f"nepoznat format ulaza: {fmt!r}")
    key = "npy" if fmt == "npy" else "raw"
    path = inputs_dir / item[key]
    if verify_hash and sha256_file(path) != item[f"{key}_sha256"]:
        raise ValueError(f"hash ulaza se ne poklapa: {path}")
    if fmt == "npy":
        x = endian.load_npy_native(path)
    elif fmt == "raw":
        x = endian.read_raw(path, item["dtype"], item["shape"], item["raw_byteorder"])
    else:
        x = endian.read_raw_naive(path, item["dtype"], item["shape"])
    if list(x.shape) != list(item["shape"]):
        raise ValueError(f"neočekivan oblik {x.shape} za {path}")
    return x
