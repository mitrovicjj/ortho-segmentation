"""Rezultati prvog punog treninga su sačuvani netaknuti i mogu se ponovo izračunati iz sačuvanih brojača.

`val_per_patch.npz` sadrži matricu konfuzije i brojače graničnih piksela po patchu. Metrike se ovdje računaju
nezavisno od notebooka, pa test pada i ako su fajlovi promijenjeni i ako zapisani rezultat ne slijedi iz brojača.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs" / "training_v2" / "final"
PATCHES = ROOT / "outputs" / "dataset_v2" / "patches.csv"
HERE = Path(__file__).parent
DATASET = json.loads((HERE / "dataset_v2.json").read_text(encoding="utf-8"))
VAL = json.loads((HERE / "val_metrics.json").read_text(encoding="utf-8"))
CLASSES = ["background", "building", "vegetation", "road", "water"]
TOLERANCES = ["1", "2", "3", "5", "9"]
SEEDS = sorted(VAL["seeds"])
EXACT = 1e-9


def class_iou(cm):
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    return np.where(union > 0, tp / np.maximum(union, 1), np.nan)


def boundary_f1(counts):
    # counts: (klasa, 4) = uparena predikcija, ukupno predikcija, upareni GT, ukupno GT
    matched_pred, total_pred, matched_gt, total_gt = (counts[:, k].astype(float) for k in range(4))
    precision, recall = matched_pred / total_pred, matched_gt / total_gt
    return 2 * precision * recall / (precision + recall)


def load_counts(seed):
    # patch_id je sačuvan kao niz objekata, pa se čita uz pickle; fajl je naš izlaz, a hash se provjerava posebnim testom
    with np.load(RUN / f"seed{seed}" / "val_per_patch.npz", allow_pickle=True) as z:
        return z["patch_id"].astype(str), z["cm"], z["bf"]


@pytest.fixture(scope="module")
def val_patches():
    patches = pd.read_csv(PATCHES, dtype={"patch_id": str})
    return patches[patches.split == "val"].reset_index(drop=True)


# ---- stvarni podaci -------------------------------------------------------------------------------------------------
@pytest.mark.data
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", ["best.pt", "train_log.csv", "train_done.json", "val_results.json", "val_per_patch.npz"])
def test_run_file_unchanged(seed, name):
    digest = hashlib.sha256((RUN / f"seed{seed}" / name).read_bytes()).hexdigest()
    assert digest == VAL["seeds"][seed]["files"][name]


@pytest.mark.data
@pytest.mark.parametrize("seed", SEEDS)
def test_training_used_the_frozen_dataset(seed):
    done = json.loads((RUN / f"seed{seed}" / "train_done.json").read_text(encoding="utf-8"))
    assert done["mask_hash"] == DATASET["mask_hash_final"]
    assert done["sanity"] is False


@pytest.mark.data
@pytest.mark.parametrize("seed", SEEDS)
def test_per_patch_counts_cover_the_whole_val_split(seed, val_patches):
    patch_id, cm, _ = load_counts(seed)
    assert (patch_id == val_patches.patch_id.to_numpy()).all()
    labelled = val_patches[[f"px_{c}" for c in range(len(CLASSES))]].sum().to_numpy()
    assert (cm.sum((0, 2)) == labelled).all()


@pytest.mark.data
@pytest.mark.parametrize("seed", SEEDS)
def test_iou_follows_from_per_patch_counts(seed):
    _, cm, _ = load_counts(seed)
    entry = VAL["seeds"][seed]
    iou = class_iou(cm.sum(0))
    assert iou == pytest.approx([entry["iou"][c] for c in CLASSES], abs=EXACT)
    assert float(np.mean(iou)) == pytest.approx(entry["miou"], abs=EXACT)


@pytest.mark.data
@pytest.mark.parametrize("seed", SEEDS)
def test_miou_without_qc_follows_from_per_patch_counts(seed, val_patches):
    _, cm, _ = load_counts(seed)
    entry = VAL["seeds"][seed]
    clean = ~(val_patches.qc_homogeneous.astype(bool) | val_patches.qc_low_evidence.astype(bool)).to_numpy()
    assert int(clean.sum()) == entry["n_clean"]
    assert float(np.nanmean(class_iou(cm[clean].sum(0)))) == pytest.approx(entry["miou_without_qc"], abs=EXACT)


@pytest.mark.data
@pytest.mark.parametrize("seed", SEEDS)
def test_boundary_f1_follows_from_per_patch_counts(seed):
    _, _, bf = load_counts(seed)
    entry = VAL["seeds"][seed]
    pooled = bf.sum(0)
    for index, tolerance in enumerate(TOLERANCES):
        assert boundary_f1(pooled[index]) == pytest.approx([entry["bf1"][tolerance][c] for c in CLASSES], abs=EXACT)


# ---- provjera mora da reaguje ---------------------------------------------------------------------------------------
def test_class_iou_on_known_matrix():
    cm = np.array([[8, 2], [1, 9]])          # klasa 0: 8 / (8 + 2 + 1), klasa 1: 9 / (9 + 2 + 1)
    assert class_iou(cm) == pytest.approx([8 / 11, 9 / 12])


def test_class_iou_is_nan_for_absent_class():
    assert np.isnan(class_iou(np.array([[5, 0], [0, 0]]))[1])


def test_boundary_f1_on_known_counts():
    assert boundary_f1(np.array([[5, 10, 5, 20]]))[0] == pytest.approx(2 * 0.5 * 0.25 / 0.75)
