"""v3: spojene klase, bez ExG pravila i soft maski, nova podjela. v2 mora ostati netaknut."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from affine import Affine
from shapely.geometry import box

from src import pipeline
from src.config import IGNORE, Config, config_for, config_v3
from src.data import smooth
from src.data.context import Context
from src.data.rasterize import compose_mask, remap_classes
from src.data.split import SplitSearch, kmeans_cell_groups, split_mask_hash
from src.provenance import Manifest

V3 = config_v3()


# ---- konfiguracija ----------------------------------------------------------------------------------------------------
def test_default_config_is_still_v2():
    cfg = Config()
    assert (cfg.DATASET_VERSION, cfg.N_CLASSES, cfg.CLASS_REMAP, cfg.SMOOTHING, cfg.UNMAPPED_GREEN_AS_IGNORE) == ("v2", 5, None, True, True)
    assert cfg.SPLIT_UNITS == "h3" and cfg.SPLIT_NOT_IN_TEST == () and cfg.SPLIT_MIN_EFFECTIVE_UNITS == 0
    assert config_for("v2") == cfg


def test_v3_config_merges_background_and_vegetation():
    assert V3.N_CLASSES == 4 and V3.CLASS_NAMES == {0: "background", 1: "building", 2: "road", 3: "water"}
    names_v2 = Config().CLASS_NAMES
    mapped = {names_v2[c]: V3.CLASS_NAMES[t] for c, t in enumerate(V3.CLASS_REMAP)}
    assert mapped == {"background": "background", "building": "building", "vegetation": "background", "road": "road", "water": "water"}


def test_v3_has_no_exg_rule_and_no_smoothing():
    assert V3.UNMAPPED_GREEN_AS_IGNORE is False and V3.SMOOTHING is False


def test_v3_keeps_v2_val_out_of_test():
    assert V3.SPLIT_NOT_IN_TEST == ("outputs/dataset_v2/splits.csv", "val")


def test_v2_manifest_snapshot_has_no_v3_keys():
    assert "CLASS_REMAP" not in Config().manifest_snapshot()
    snap = V3.manifest_snapshot()
    assert snap["CLASS_REMAP"] == (0, 1, 0, 2, 3) and snap["DATASET_VERSION"] == "v3" and snap["SMOOTHING"] is False


def test_unknown_version_is_an_error():
    with pytest.raises(ValueError):
        config_for("v4")


# ---- preslikavanje klasa ----------------------------------------------------------------------------------------------
def test_remap_maps_every_osm_class_and_keeps_ignore():
    mask = np.array([[0, 1, 2], [3, 4, IGNORE]], np.uint8)
    assert remap_classes(mask, V3.CLASS_REMAP).tolist() == [[0, 1, 0], [2, 3, IGNORE]]


def _layers():
    def gdf(geoms, **kw):
        return gpd.GeoDataFrame({"geometry": geoms, **kw}, crs=V3.EXPECTED_CRS)

    return {"vegetation": gdf([box(0, 0, 100, 50)]),
            "roads": gdf([box(10, 10, 60, 20), box(75, 12, 95, 16)], is_bridge=[False, True]),
            "buildings": gdf([box(40, 10, 70, 40)]),
            "water": gdf([box(60, 0, 100, 30)]),
            "ignore": gdf([box(0, 60, 30, 100), box(0, 30, 30, 50), box(45, 15, 50, 18)])}


@pytest.mark.parametrize("name, xy, expected", [
    ("vegetacija postaje background", (5, 5), 0), ("put", (15, 12), 2), ("zgrada preko puta", (45, 12), 1),
    ("voda preko zgrade", (65, 25), 3), ("most preko vode", (80, 14), 2), ("ignore preko background", (10, 80), IGNORE),
    ("ignore preko vegetacije", (10, 40), IGNORE), ("ignore ne preko zgrade", (47, 16), 1), ("background", (90, 90), 0)])
def test_priority_is_unchanged_after_remap(name, xy, expected):
    mask = remap_classes(compose_mask(_layers(), Affine(1, 0, 0, 0, -1, 100), (100, 100)), V3.CLASS_REMAP)
    x, y = xy
    assert int(mask[99 - y, x]) == expected, name
    assert set(np.unique(mask)) <= {0, 1, 2, 3, IGNORE}


# ---- podjela ----------------------------------------------------------------------------------------------------------
def test_kmeans_groups_are_deterministic_and_cover_all_cells():
    xy = np.random.default_rng(0).uniform(0, 50, (60, 2))
    a, b = kmeans_cell_groups(xy, 8, seed=3), kmeans_cell_groups(xy, 8, seed=3)
    assert (a == b).all() and len(a) == 60 and set(a) <= set(range(8))


def _grid_search(cfg, n=12, not_test=None):
    # n x n patcheva; H3 "ćelija" = blok 2x2 patcha; klase raspoređene po koloni da obilježja nisu ista svuda
    rows = []
    for i in range(n):
        for j in range(n):
            px = np.zeros(cfg.N_CLASSES, int)
            px[j % cfg.N_CLASSES] = 300_000
            px[1] += 5_000 * (i % 3)
            rows.append(dict(patch_id=f"p{i}_{j}", hex_id=f"h{i // 2}_{j // 2}", tile_i=i, tile_j=j, homogeneity=0.5,
                             **{f"px_{c}": int(px[c]) for c in range(cfg.N_CLASSES)}))
    V = pd.DataFrame(rows)
    ctx = SimpleNamespace(cfg=cfg, n_rows=n, n_cols=n)
    return V, SplitSearch(ctx, V, not_test)


def test_forbidden_patches_never_land_in_test():
    cfg = replace(V3, MIN_UNITS_PER_SPLIT=2, SPLIT_MIN_EFFECTIVE_UNITS=0)
    V, _ = _grid_search(cfg)
    forbidden = (V.tile_j < 6).to_numpy()                  # lijeva polovina ne smije u test
    _, search = _grid_search(cfg, not_test=forbidden)
    best, n_valid = search.search(search.group_units(12, seed=1), K=400, seed=0, res=9)
    assert n_valid > 0 and best is not None
    assert not (best["st"][forbidden] == 2).any()
    assert (best["st"] == 2).any()


def test_local_search_does_not_make_the_score_worse():
    cfg = replace(V3, MIN_UNITS_PER_SPLIT=2, SPLIT_MIN_EFFECTIVE_UNITS=0)
    _, search = _grid_search(cfg)
    units = search.group_units(12, seed=1)
    no_local, _ = SplitSearch(SimpleNamespace(cfg=replace(cfg, SPLIT_LOCAL_SEARCH=False), n_rows=12, n_cols=12), search.V).search(units, 200, 0, 9)
    with_local, _ = search.search(units, 200, 0, 9)
    assert with_local["score"] <= no_local["score"] + 1e-12


def test_water_edge_feature_is_added_only_for_v3():
    _, s3 = _grid_search(V3)
    _, s2 = _grid_search(Config())
    assert s3.feat_names[-1] == "patcheva sa ivicom vode" and len(s3.overall) == 4 + 2 + 1
    assert "patcheva sa ivicom vode" not in s2.feat_names and len(s2.overall) == 5 + 2


def test_effective_units_count_only_units_with_15_patches():
    _, search = _grid_search(V3)
    st = np.zeros(len(search.V), int)
    codes = np.zeros(len(search.V), int)
    codes[:10] = 1                                         # jedinica 1 ima samo 10 patcheva
    st[codes == 1] = 1
    assert search.effective_units(st, codes, np.ones(len(st), bool)) == [1, 0, 0]


# ---- zaglađivanje isključeno ------------------------------------------------------------------------------------------
def test_disabled_smoothing_keeps_hard_masks_and_writes_no_soft_masks(tmp_path):
    masks = tmp_path / "masks"
    masks.mkdir()
    Q = pd.DataFrame({"patch_id": ["a", "b", "c"], "split": ["train", "val", "test"]})
    for pid in Q.patch_id:
        np.save(masks / f"{pid}.npy", np.zeros((4, 4), np.uint8))
    ctx = SimpleNamespace(cfg=V3, Q=Q, is_train=Q.split == "train", manifest=Manifest(tmp_path, V3),
                          dirs={"masks": masks, "masks_soft": tmp_path / "masks_soft_sigma2"},
                          mask_hash_at_split={s: split_mask_hash(Q, s, masks) for s in ("train", "val", "test")})
    smooth.run(ctx)
    assert (Q.label_type == "hard").all() and (Q.soft_mask_file == "").all() and not Q.smooth_zone.any()
    assert not (tmp_path / "masks_soft_sigma2").exists()
    assert ctx.manifest.data["derived"]["smoothing"]["enabled"] is False


def test_disabled_smoothing_fails_if_a_hard_mask_changed(tmp_path):
    masks = tmp_path / "masks"
    masks.mkdir()
    Q = pd.DataFrame({"patch_id": ["a"], "split": ["val"]})
    np.save(masks / "a.npy", np.zeros((4, 4), np.uint8))
    hashes = {s: split_mask_hash(Q, s, masks) for s in ("train", "val", "test")}
    np.save(masks / "a.npy", np.ones((4, 4), np.uint8))
    ctx = SimpleNamespace(cfg=V3, Q=Q, is_train=Q.split == "train", manifest=Manifest(tmp_path, V3),
                          dirs={"masks": masks, "masks_soft": tmp_path / "masks_soft_sigma2"}, mask_hash_at_split=hashes)
    with pytest.raises(AssertionError):
        smooth.run(ctx)


def test_context_without_smoothing_creates_no_soft_mask_directory(tmp_path):
    Context(V3, tmp_path / "out", tmp_path / "x.tif", figures=False)
    assert (tmp_path / "out" / "masks").exists() and not (tmp_path / "out" / "masks_soft_sigma2").exists()


# ---- komanda ----------------------------------------------------------------------------------------------------------
def test_v3_default_output_is_dataset_v3():
    assert pipeline.default_out(V3) == pipeline.ROOT / "outputs" / "dataset_v3"
    assert pipeline.default_out(replace(V3, DEBUG_MAX_TILES=120)) == pipeline.ROOT / "outputs" / "dataset_v3_debug"


def test_existing_v3_is_refused_but_a_new_one_is_allowed(tmp_path, monkeypatch):
    target = tmp_path / "dataset_v3"
    monkeypatch.setattr(pipeline, "CREATE_ONCE", [target])
    pipeline.check_out(target)                             # još ne postoji: dozvoljeno
    target.mkdir()
    (target / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        pipeline.check_out(target)
