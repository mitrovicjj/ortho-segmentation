"""`outputs/dataset_v3` je tačno v2 sa spojenim klasama, bez ExG pravila i soft maski, uz novu podjelu.

Testovi porede v3 sa zamrznutim v2 piksel po piksel i provjeravaju golden vrijednosti v3 (`dataset_v3.json`).
Pad testa znači da je v3 ili v2 promijenjen. Golden vrijednosti se ne ažuriraju da bi test prošao.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "outputs" / "dataset_v2"
V3 = ROOT / "outputs" / "dataset_v3"
HERE = Path(__file__).parent
GOLDEN_V2 = json.loads((HERE / "dataset_v2.json").read_text(encoding="utf-8"))
GOLDEN_PATH = HERE / "dataset_v3.json"
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8")) if GOLDEN_PATH.exists() else None
REMAP = np.array([0, 1, 0, 2, 3], np.uint8)
IGNORE = 255


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_dir(path, pattern="*.npy"):
    h = hashlib.sha256()
    for p in sorted(Path(path).glob(pattern)):
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


@pytest.fixture(scope="module")
def tables():
    p2 = pd.read_csv(V2 / "patches.csv", dtype={"patch_id": str})
    p3 = pd.read_csv(V3 / "patches.csv", dtype={"patch_id": str})
    return p2, p3


@pytest.mark.data
def test_same_patches_as_v2(tables):
    p2, p3 = tables
    assert set(p2.patch_id) == set(p3.patch_id)


@pytest.mark.data
def test_images_are_identical_to_v2():
    assert sha256_dir(V3 / "images") == GOLDEN_V2["directories"]["images"]


@pytest.mark.data
def test_same_osm_layers_and_alignment_as_v2():
    for rel in ("osm_raw/buildings.geojson", "osm_raw/roads.geojson", "osm_raw/water.geojson", "osm_raw/vegetation.geojson",
                "layers/buildings.geojson", "layers/roads.geojson", "layers/vegetation.geojson", "layers/water.geojson",
                "layers/ignore.geojson", "alignment/tolerances.json"):
        assert sha256_file(V3 / rel) == GOLDEN_V2["files"][rel], rel


@pytest.mark.data
def test_masks_are_v2_masks_with_merged_classes_and_exg_pixels_returned(tables):
    # gdje v2 nije ignore: v3 = preslikana v2 klasa; gdje je v2 ignore: v3 je ignore ili background,
    # a background je tačno onoliko piksela koliko je ExG pravilo u v2 isključilo
    p2, _ = tables
    for row in p2.itertuples():
        m2, m3 = np.load(V2 / row.mask_file), np.load(V3 / "masks" / f"{row.patch_id}.npy")
        known = m2 != IGNORE
        assert (m3[known] == REMAP[m2[known]]).all(), row.patch_id
        assert set(np.unique(m3[~known])) <= {0, IGNORE}, row.patch_id
        assert int((m3[~known] == 0).sum()) == int(row.px_ignore_exg), row.patch_id


@pytest.mark.data
def test_pixel_counts_match_merged_v2_counts(tables):
    p2, p3 = tables
    a = p2.set_index("patch_id").sort_index()
    b = p3.set_index("patch_id").loc[a.index]
    assert (b.px_0 == a.px_0 + a.px_2 + a.px_ignore_exg).all()
    assert (b.px_1 == a.px_1).all() and (b.px_2 == a.px_3).all() and (b.px_3 == a.px_4).all()
    assert (b.px_ignore == a.px_ignore - a.px_ignore_exg).all() and (b.px_ignore_exg == 0).all()


@pytest.mark.data
def test_no_soft_masks_in_v3(tables):
    _, p3 = tables
    assert (p3.label_type == "hard").all() and p3.soft_mask_file.isna().all()
    assert not (V3 / "masks_soft_sigma2").exists()


@pytest.mark.data
def test_no_v2_val_patch_in_v3_test(tables):
    p2, p3 = tables
    v2_val = set(p2.patch_id[p2.split == "val"])
    assert not (p3.split.eq("test") & p3.patch_id.isin(v2_val)).any()


@pytest.mark.data
def test_v3_patches_of_different_splits_never_touch(tables):
    # nezavisno od pipeline-a: između patcheva različitih skupova mora biti bar jedan patch prstena (Čebiševljevo rastojanje >= 2)
    _, p3 = tables
    used = p3[p3.split.isin(["train", "val", "test"])]
    ti, tj, sp = used.tile_i.to_numpy(), used.tile_j.to_numpy(), used.split.to_numpy(dtype=object)
    cheb = np.maximum(np.abs(ti[:, None] - ti[None, :]), np.abs(tj[:, None] - tj[None, :]))
    assert cheb[sp[:, None] != sp[None, :]].min() >= 2


@pytest.mark.data
def test_v3_every_h3_cell_and_split_unit_is_in_one_split(tables):
    _, p3 = tables
    used = p3[p3.split.isin(["train", "val", "test"])]
    assert (used.groupby("hex_id").split.nunique() == 1).all()
    assert (used.groupby("split_unit").split.nunique() == 1).all()


@pytest.mark.data
def test_v3_val_and_test_have_at_least_four_real_units(tables):
    _, p3 = tables
    for split in ("val", "test"):
        sizes = p3[p3.split == split].groupby("split_unit").size()
        assert int((sizes >= 15).sum()) >= 4, split


# ---- golden vrijednosti v3 (zapisane pri zamrzavanju) --------------------------------------------------------------
@pytest.mark.data
def test_v3_golden_values_exist():
    assert GOLDEN is not None, "tests/golden/dataset_v3.json ne postoji: v3 nije zamrznut"


@pytest.mark.data
@pytest.mark.parametrize("rel", sorted(GOLDEN["files"]) if GOLDEN else [])
def test_v3_file_unchanged(rel):
    assert sha256_file(V3 / rel) == GOLDEN["files"][rel]


@pytest.mark.data
@pytest.mark.parametrize("name", sorted(GOLDEN["directories"]) if GOLDEN else [])
def test_v3_directory_unchanged(name):
    assert sha256_dir(V3 / name) == GOLDEN["directories"][name]


@pytest.mark.data
def test_v3_split_mask_hash_unchanged(tables):
    assert GOLDEN is not None
    _, p3 = tables
    for split in ("train", "val", "test"):
        h = hashlib.sha256()
        for pid in sorted(p3[p3.split == split].patch_id):
            h.update(pid.encode())
            h.update(np.load(V3 / "masks" / f"{pid}.npy").tobytes())
        assert h.hexdigest() == GOLDEN["mask_hash_final"][split], split
