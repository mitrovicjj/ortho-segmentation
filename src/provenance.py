"""Hash, verzije i manifest: sve što se bilježi uz svaki izlaz."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parent
DATASET_LIBRARIES = ("numpy", "pandas", "scipy", "rasterio", "geopandas", "shapely", "pyproj", "h3", "osmnx", "matplotlib")


def library_versions(names=DATASET_LIBRARIES):
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in names:
        try:
            out[name] = __import__(name).__version__
        except Exception as e:                       # biblioteka ne mora biti instalirana
            out[name] = f"nedostupno ({type(e).__name__})"
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _clean_nan(o):
    # rekurzivno zamjenjuje NaN/inf sa None da JSON ostane validan
    if isinstance(o, dict):
        return {str(k): _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nan(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def write_json(obj, path):
    Path(path).write_text(json.dumps(_clean_nan(obj), indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_dir(path, pattern="*"):
    # hash direktorijuma = hash nad sortiranim parovima (ime fajla, hash fajla)
    h = hashlib.sha256()
    for p in sorted(Path(path).glob(pattern)):
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def code_hash(root=SRC_ROOT):
    # hash svih .py fajlova u src/, da izlaz bude vezan za tačnu verziju koda i bez gita (npr. u Colab-u)
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*.py")):
        h.update(str(p.relative_to(root)).replace("\\", "/").encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


class Manifest:
    """Zapis o jednom izvršavanju: seed, verzije, ulazi, izlazi i izvedene vrijednosti."""

    def __init__(self, out, cfg):
        self.out = Path(out)
        self.data = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "seed": cfg.SEED, "debug_max_tiles": cfg.DEBUG_MAX_TILES, "libraries": library_versions(), "code_hash": code_hash(),
            "inputs": {}, "outputs": {}, "derived": {}, "config": cfg.manifest_snapshot(),
        }

    def save(self):
        write_json(self.data, self.out / "manifest.json")

    def register(self, path, note=""):
        # upisuje hash izlaznog fajla (pozvati odmah poslije upisa)
        p = Path(path)
        self.data["outputs"][str(p.relative_to(self.out))] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "note": note}
