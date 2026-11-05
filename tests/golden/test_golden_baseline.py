"""Zamrznuti skup je tačno onaj na kojem je urađen prvi puni trening.

Pad ovog testa znači da su ulazi ili `outputs/dataset_v2/` promijenjeni. Golden vrijednosti se ne ažuriraju
da bi test prošao (vidi README.md u ovom direktorijumu).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "outputs" / "dataset_v2"
ORTHO = ROOT / "data" / "campus.tif"
HERE = Path(__file__).parent
GOLDEN = json.loads((HERE / "dataset_v2.json").read_text(encoding="utf-8"))
VAL = json.loads((HERE / "val_metrics.json").read_text(encoding="utf-8"))
CLASSES = ["background", "building", "vegetation", "road", "water"]


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_dir(path, pattern="*.npy"):
    # isti postupak kao u dataset_preparation.ipynb: hash nad sortiranim parovima (ime fajla, hash fajla)
    h = hashlib.sha256()
    for p in sorted(Path(path).glob(pattern)):
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def split_mask_hash(patches, split, root):
    # isti postupak kao u oba notebooka: patch_id i bajtovi maske, sortirano po patch_id
    h = hashlib.sha256()
    for patch_id in sorted(patches[patches.split == split].patch_id):
        h.update(patch_id.encode())
        h.update(np.load(root / "masks" / f"{patch_id}.npy").tobytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def patches():
    return pd.read_csv(DATASET / "patches.csv", dtype={"patch_id": str})


# ---- stvarni podaci -------------------------------------------------------------------------------------------------
@pytest.mark.data
def test_ortho_input_unchanged():
    assert sha256_file(ORTHO) == GOLDEN["inputs"]["campus.tif"]


@pytest.mark.data
@pytest.mark.parametrize("rel", sorted(GOLDEN["files"]))
def test_dataset_file_unchanged(rel):
    assert sha256_file(DATASET / rel) == GOLDEN["files"][rel]


@pytest.mark.data
@pytest.mark.parametrize("name", sorted(GOLDEN["directories"]))
def test_dataset_directory_unchanged(name):
    assert sha256_dir(DATASET / name) == GOLDEN["directories"][name]


@pytest.mark.data
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_split_mask_hash_unchanged(patches, split):
    assert split_mask_hash(patches, split, DATASET) == GOLDEN["mask_hash_final"][split]


@pytest.mark.data
def test_patch_counts_unchanged(patches):
    assert patches.split.value_counts().to_dict() == GOLDEN["counts"]["patches_per_split"]
    assert int((patches.label_type == "smoothed").sum()) == GOLDEN["counts"]["smoothed_train_patches"]


# ---- sama provjera mora da reaguje ----------------------------------------------------------------------------------
def _sample_dir(tmp_path):
    (tmp_path / "a.npy").write_bytes(b"maska a")
    (tmp_path / "b.npy").write_bytes(b"maska b")
    return tmp_path


def test_directory_hash_detects_changed_byte(tmp_path):
    before = sha256_dir(_sample_dir(tmp_path))
    (tmp_path / "b.npy").write_bytes(b"maska c")
    assert sha256_dir(tmp_path) != before


def test_directory_hash_detects_renamed_file(tmp_path):
    before = sha256_dir(_sample_dir(tmp_path))
    (tmp_path / "b.npy").rename(tmp_path / "c.npy")
    assert sha256_dir(tmp_path) != before


def test_directory_hash_detects_missing_file(tmp_path):
    before = sha256_dir(_sample_dir(tmp_path))
    (tmp_path / "b.npy").unlink()
    assert sha256_dir(tmp_path) != before


def test_missing_file_is_an_error_not_a_skip(tmp_path):
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "ne_postoji.csv")


# ---- zapis val metrika je dosljedan ---------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", sorted(VAL["seeds"]))
def test_val_golden_miou_is_mean_of_class_iou(seed):
    entry = VAL["seeds"][seed]
    assert set(entry["iou"]) == set(CLASSES)
    # IoU je zapisan na 3 decimale, pa prosjek smije odstupati najviše za grešku zaokruživanja
    assert abs(np.mean([entry["iou"][c] for c in CLASSES]) - entry["best_val_miou"]) <= 0.0006


@pytest.mark.parametrize("seed", sorted(VAL["seeds"]))
def test_val_golden_ci_contains_miou(seed):
    entry = VAL["seeds"][seed]
    low, high = entry["miou_ci95"]
    assert low <= entry["miou"] <= high
