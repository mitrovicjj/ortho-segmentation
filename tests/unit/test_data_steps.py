"""Provjere koje su bile `assert`-i u notebooku pripreme skupa, plus slučajevi sa lošim ulazom koji moraju pasti."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from affine import Affine
from shapely.geometry import box

from src.config import IGNORE, Config
from src.data.align import canny, shift_mask
from src.data.patches import make_patch_id
from src.data.rasterize import apply_unmapped_green, compose_mask
from src.data.smooth import gaussian_soft_mask
from src.data.split import buffer_flags, leakage_checks

CFG = Config()


# ---- Canny ------------------------------------------------------------------------------------------------------------
def test_canny_gives_contour_of_a_square():
    image = np.zeros((80, 80), np.float32)
    image[20:60, 20:60] = 200
    edges = canny(image, CFG.CANNY_LOW, CFG.CANNY_HIGH, CFG.CANNY_SIGMA)
    assert edges.sum() > 100 and not edges[40, 40] and edges[17:23, 30:50].any()


def test_canny_finds_nothing_on_flat_image():
    assert not canny(np.full((40, 40), 120, np.float32), CFG.CANNY_LOW, CFG.CANNY_HIGH, CFG.CANNY_SIGMA).any()


def test_shift_mask_moves_right_and_down_and_fills_with_zeros():
    mask = np.zeros((5, 5), bool)
    mask[0, 0] = True
    moved = shift_mask(mask, 2, 1)
    assert moved[1, 2] and moved.sum() == 1


# ---- prioritet rasterizacije ------------------------------------------------------------------------------------------
def _layers():
    def gdf(geoms, **kw):
        return gpd.GeoDataFrame({"geometry": geoms, **kw}, crs=CFG.EXPECTED_CRS)

    return {"vegetation": gdf([box(0, 0, 100, 50)]),
            "roads": gdf([box(10, 10, 60, 20), box(75, 12, 95, 16)], is_bridge=[False, True]),
            "buildings": gdf([box(40, 10, 70, 40)]),
            "water": gdf([box(60, 0, 100, 30)]),
            "ignore": gdf([box(0, 60, 30, 100), box(0, 30, 30, 50), box(45, 15, 50, 18)])}


@pytest.fixture(scope="module")
def mask():
    return compose_mask(_layers(), Affine(1, 0, 0, 0, -1, 100), (100, 100))


@pytest.mark.parametrize("name, xy, expected", [
    ("vegetacija", (5, 5), 2), ("put", (15, 12), 3), ("zgrada preko puta", (45, 12), 1), ("voda preko zgrade", (65, 25), 4),
    ("most preko vode", (80, 14), 3), ("ignore preko background", (10, 80), IGNORE), ("ignore preko vegetacije", (10, 40), IGNORE),
    ("ignore ne preko zgrade", (47, 16), 1), ("background", (90, 90), 0), ("voda", (95, 5), 4)])
def test_rasterization_priority(mask, name, xy, expected):
    x, y = xy
    assert int(mask[99 - y, x]) == expected, name


def test_mask_contains_only_known_values(mask):
    assert set(np.unique(mask)) <= {0, 1, 2, 3, 4, IGNORE}


# ---- nemapirano zelenilo ----------------------------------------------------------------------------------------------
def test_unmapped_green_becomes_ignore_but_small_blob_stays():
    rgb = np.full((60, 60, 3), 120, np.uint8)
    rgb[10:40, 10:40] = (60, 180, 60)
    rgb[50:52, 50:52] = (60, 180, 60)
    out, n = apply_unmapped_green(np.zeros((60, 60), np.uint8), rgb, 0.1, CFG.MIN_GREEN_BLOB_PX)
    assert out[25, 25] == IGNORE and out[50, 50] == 0 and out[2, 2] == 0 and n == 900


def test_unmapped_green_does_not_touch_other_classes():
    rgb = np.full((60, 60, 3), 120, np.uint8)
    rgb[10:40, 10:40] = (60, 180, 60)
    out, _ = apply_unmapped_green(np.ones((60, 60), np.uint8), rgb, 0.1, CFG.MIN_GREEN_BLOB_PX)
    assert (out == 1).all()


# ---- stabilan ID ------------------------------------------------------------------------------------------------------
def test_patch_id_depends_only_on_hexagon_and_coordinates():
    assert make_patch_id("891e1b12a37ffff", 640, 1280) == "891e1b12a37ffff_000640_001280"
    assert make_patch_id("891e1b12a37ffff", 640, 1280) == make_patch_id("891e1b12a37ffff", 640.0, 1280.0)


# ---- split i curenje --------------------------------------------------------------------------------------------------
def _grid_table():
    rows = [dict(patch_id=f"p{r}_{c}", hex_id=("a" if c < 4 else "b"), row=r * CFG.PATCH, col=c * CFG.PATCH, split=("train" if c < 3 else "val" if c > 4 else "buffer"))
            for r in range(3) for c in range(8)]
    return pd.DataFrame(rows)


def test_leakage_check_passes_on_correct_split():
    assert leakage_checks(_grid_table(), CFG.PATCH, CFG.BUFFER_TILES)["ok"]


def test_leakage_check_catches_overlapping_window_from_another_split():
    table = _grid_table()
    extra = table[table.split == "train"].iloc[[0]].copy()
    extra["row"] += CFG.PATCH // 2
    extra["split"], extra["patch_id"] = "val", "namjerno_preklopljen"
    result = leakage_checks(pd.concat([table, extra]), CFG.PATCH, CFG.BUFFER_TILES)
    assert result["ok"] is False and result["pixel_overlap_pairs_cross_split"] >= 1


def test_leakage_check_catches_gap_smaller_than_buffer():
    table = _grid_table()
    table.loc[(table.col == 3 * CFG.PATCH), "split"] = "val"
    table.loc[(table.col == 3 * CFG.PATCH), "hex_id"] = "b"
    assert leakage_checks(table, CFG.PATCH, CFG.BUFFER_TILES)["ok"] is False


def test_leakage_check_catches_hexagon_in_two_splits():
    table = _grid_table()
    table.loc[table.col == 5 * CFG.PATCH, "hex_id"] = "a"
    assert leakage_checks(table, CFG.PATCH, CFG.BUFFER_TILES)["hexes_in_multiple_splits"] == 1


def test_buffer_flags_marks_both_sides_of_a_border():
    ti, tj = np.zeros(4, int), np.arange(4)
    flags = buffer_flags(np.array([0, 0, 1, 1]), ti, tj, 1, 4, 1)
    assert flags.tolist() == [False, True, True, False]


# ---- zaglađivanje -----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def soft():
    hard = np.zeros((40, 40), np.uint8)
    hard[:, 20:] = 1
    hard[0:5, 0:5] = IGNORE
    return hard, gaussian_soft_mask(hard, CFG.SIGMA_SMOOTH, CFG.N_CLASSES)


def test_soft_mask_sums_to_one_on_valid_pixels(soft):
    hard, s = soft
    assert np.allclose(s[:, hard != IGNORE].sum(axis=0), 1.0, atol=1e-5)


def test_soft_mask_keeps_ignore_as_zero_vector(soft):
    hard, s = soft
    assert (s[:, hard == IGNORE] == 0).all()


def test_soft_mask_edge_profile_matches_sigma(soft):
    _, s = soft
    assert 0.3 < s[1, 20, 19] < 0.7 and s[1, 20, 25] > 0.99 and s[1, 20, 14] < 0.01
