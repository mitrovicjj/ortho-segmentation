"""Zajedničko za analize: putanje, metrike i upis rezultata sa porijeklom.

Analize samo čitaju zamrznute skupove i rezultate treninga, i ništa u njima ne mijenjaju. Mali rezultati idu u
`analysis/results/` (u gitu, da se svaki broj iz rada može provjeriti), a veliki međurezultati, logiti i slike, idu
u `outputs/analysis/` (van gita).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from src.provenance import library_versions, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "outputs" / "dataset_v2"
TRAIN_V2 = ROOT / "outputs" / "training_v2" / "final"
RESULTS = ROOT / "analysis" / "results"
LARGE = ROOT / "outputs" / "analysis"
SEEDS = ("42", "123")
IGNORE = 255
C5 = ["background", "building", "vegetation", "road", "water"]
C4 = ["background+vegetation", "building", "road", "water"]
MERGE_V2_TO_V3 = np.array([0, 1, 0, 2, 3])          # v2 klasa -> v3 klasa: background i vegetation postaju jedna klasa
LIBS = ("numpy", "pandas", "scipy", "torch", "transformers", "h3", "matplotlib")


def iou(cm):
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1) - tp
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan)


def confusion(pred, gt, n=5):
    # redovi = OSM oznaka, kolone = predikcija; ignore pikseli se ne broje
    v = gt != IGNORE
    return np.bincount(gt[v].astype(np.int64) * n + pred[v].astype(np.int64), minlength=n * n).reshape(n, n)


def merge_cm(cm, mapping=MERGE_V2_TO_V3):
    k = int(mapping.max()) + 1
    out = np.zeros((k, k))
    for a in range(len(mapping)):
        for b in range(len(mapping)):
            out[mapping[a], mapping[b]] += cm[a, b]
    return out


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def save_result(name, results, script, inputs, seed=None):
    """Upisuje `analysis/results/<name>.json`: rezultati, skripta i njen hash, seed, verzije biblioteka i hash ulaza."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "script": rel(script), "script_sha256": sha256_file(script), "seed": seed,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "libraries": library_versions(LIBS), "inputs": {rel(p): sha256_file(p) for p in inputs}, "results": results,
    }
    path = RESULTS / f"{name}.json"
    write_json(payload, path)
    print("upisano:", rel(path))
    return path


def r(x, nd=4):
    # zaokruživanje za JSON (NaN ostaje None)
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, nd) for v in x]
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)
