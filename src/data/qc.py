"""Koraci visual i qc: uzorak za QGIS i QC odluke sa zapisom razloga i metrike.

Patchevi se ne brišu: train dobija manju težinu uzorka, a val i test samo oznaku.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import windows as rwin
from rasterio.windows import Window
from shapely.geometry import box
from tqdm import tqdm

from src.data import plots
from src.data.rasterize import build_tile
from src.data.split import SPLIT_NAMES, split_mask_hash


def load_patch(ctx, pid, i, j):
    ip = ctx.dirs["images"] / f"{pid}.npy"
    if ip.exists():
        return np.load(ip), np.load(ctx.dirs["masks"] / f"{pid}.npy")
    with rasterio.open(ctx.ortho_path) as src:
        rgb, msk, _, _ = build_tile(ctx, src, i, j)
    return rgb, msk


def visual_sample(ctx):
    # uzorak od 50 patcheva za vizuelnu provjeru u QGIS-u
    cfg = ctx.cfg
    V, qgis, patch = ctx.V, ctx.dirs["qgis"], cfg.PATCH
    cand_v = V[(V.split.isin(SPLIT_NAMES)) & (V.px_1 >= cfg.MIN_BUILDING_PX_FOR_QC)]
    rng_v = np.random.default_rng(cfg.SEED + 11)
    vis = cand_v.iloc[rng_v.permutation(len(cand_v))[:min(cfg.VISUAL_CHECK_N, len(cand_v))]].copy().reset_index(drop=True)
    (qgis / "rgb").mkdir(exist_ok=True)
    (qgis / "mask").mkdir(exist_ok=True)
    for d_ in (qgis / "rgb", qgis / "mask"):          # paket iz ranijeg izvršavanja (drugačiji uzorak) se zamjenjuje
        for f_ in d_.glob("*.tif"):
            f_.unlink()

    geoms, recs_v = [], []
    for t in tqdm(vis.itertuples(index=False), total=len(vis), desc="QGIS paket"):
        rgb, msk = load_patch(ctx, t.patch_id, t.tile_i, t.tile_j)
        win = Window(t.tile_j * patch, t.tile_i * patch, patch, patch)
        prof = dict(driver="GTiff", height=patch, width=patch, crs=ctx.raster_crs, transform=rwin.transform(win, ctx.transform), compress="lzw")
        with rasterio.open(qgis / "rgb" / f"{t.patch_id}.tif", "w", count=3, dtype="uint8", **prof) as dst:
            dst.write(np.moveaxis(rgb, -1, 0))
        with rasterio.open(qgis / "mask" / f"{t.patch_id}.tif", "w", count=1, dtype="uint8", **prof) as dst:
            dst.write(msk, 1)
        geoms.append(box(*rwin.bounds(win, ctx.transform)))
        recs_v.append(dict(patch_id=t.patch_id, split=t.split, building_pct=round(100 * t.px_1 / patch ** 2, 2), evid_ratio=round(t.evid_ratio, 3)))
    gpd.GeoDataFrame(recs_v, geometry=geoms, crs=ctx.raster_crs).to_file(qgis / "index.gpkg", driver="GPKG")
    pd.DataFrame({"patch_id": vis.patch_id, "split": vis.split, "verdict": "", "notes": ""}).to_csv(qgis / "qgis_verdicts_template.csv", index=False)
    ctx.manifest.register(qgis / "index.gpkg")
    ctx.manifest.register(qgis / "qgis_verdicts_template.csv")
    ctx.vis = vis
    plots.visual_gallery(ctx)

    verdicts_path = qgis / "qgis_verdicts.csv"
    ctx.verdicts = None
    if verdicts_path.exists():
        verdicts = pd.read_csv(verdicts_path)
        ctx.verdicts = verdicts[verdicts.verdict.isin(["ok", "offset", "mismatch"])]
    ctx.manifest.data["derived"]["visual_check"] = {"n_sampled": len(vis), "verdicts_available": ctx.verdicts is not None}
    ctx.manifest.save()


def youden_threshold(ratio, bad):
    P_, N_ = int(bad.sum()), int((~bad).sum())
    best_ = (-1.0, np.nan)
    for t_ in np.unique(ratio):
        pred = ratio <= t_
        j_ = (pred & bad).sum() / P_ - (pred & ~bad).sum() / N_
        if j_ > best_[0]:
            best_ = (float(j_), float(t_))
    return best_


def run(ctx):
    cfg = ctx.cfg
    Q = ctx.V.copy()
    Q["sample_weight"] = 1.0
    Q["building_share"] = Q["px_1"] / (cfg.PATCH * cfg.PATCH)
    Q["has_buildings"] = Q["px_1"] >= cfg.MIN_BUILDING_PX_FOR_QC
    Q["qc_homogeneous"] = Q["homogeneity"] >= cfg.HOMOGENEOUS_FRAC

    train_b = Q[(Q.split == "train") & Q.has_buildings & Q.evid_ratio.notna()]
    assert len(train_b) >= 10, "premalo train patcheva sa zgradama za izvođenje praga"

    low_evid_thr = float(np.percentile(train_b.evid_ratio, cfg.LOW_EVIDENCE_PCTL))
    thr_source = f"{cfg.LOW_EVIDENCE_PCTL}. percentil evid_ratio u train-u (NEKALIBRISANO: nema ocjena iz QGIS-a)"
    youden = None
    if ctx.verdicts is not None and len(ctx.verdicts) >= 30:
        lab = ctx.verdicts.merge(Q[["patch_id", "evid_ratio"]], on="patch_id").dropna(subset=["evid_ratio"])
        bad = lab.verdict.isin(["offset", "mismatch"]).values
        if bad.sum() >= 5 and (~bad).sum() >= 5:
            j_, t_ = youden_threshold(lab.evid_ratio.values, bad)
            low_evid_thr, youden, thr_source = t_, j_, f"kalibrisano na {len(lab)} QGIS ocjena (Youden J = {j_:.2f})"

    Q["qc_low_evidence"] = Q["has_buildings"] & Q["evid_ratio"].notna() & (Q["evid_ratio"] <= low_evid_thr)
    is_train = Q.split == "train"
    Q.loc[is_train & Q.qc_homogeneous, "sample_weight"] = cfg.HOMOGENEOUS_WEIGHT
    Q.loc[is_train & Q.qc_low_evidence, "sample_weight"] = np.minimum(Q.loc[is_train & Q.qc_low_evidence, "sample_weight"], cfg.LOW_EVIDENCE_WEIGHT)

    # zapis svake odluke
    dec = []

    def add_dec(df_, decision, reason, metric, value_col, threshold, weight=np.nan, source=""):
        for r_ in df_.itertuples(index=False):
            dec.append(dict(patch_id=r_.patch_id, split=r_.split, decision=decision, reason=reason, metric=metric,
                            value=getattr(r_, value_col) if value_col else np.nan, threshold=threshold, weight_applied=weight, threshold_source=source))

    # nodata (objektivno, prije splita) i prsten (zaštita od curenja)
    for r_ in ctx.pa[~ctx.pa.valid].itertuples(index=False):
        dec.append(dict(patch_id=r_.patch_id, split="n/a", decision="exclude", reason="nodata_prozor", metric="nodata_frac",
                        value=r_.nodata_frac, threshold=cfg.NODATA_MAX_FRAC, weight_applied=0.0, threshold_source="konfiguracija (>50% crnih piksela)"))
    add_dec(Q[Q.split == "buffer"], "exclude_from_splits", "zaštitni_prsten_izmedju_skupova", "buffer_dist_tiles", "buffer_dist_tiles", cfg.BUFFER_TILES, 0.0, "konfiguracija (BUFFER_TILES)")
    add_dec(Q[is_train & Q.qc_homogeneous], "weight", "homogen_patch", "homogeneity", "homogeneity", cfg.HOMOGENEOUS_FRAC, cfg.HOMOGENEOUS_WEIGHT, "konfiguracija (95%)")
    add_dec(Q[is_train & Q.qc_low_evidence], "weight", "slab_dokaz_o_ivicama_zgrada", "evid_ratio", "evid_ratio", low_evid_thr, cfg.LOW_EVIDENCE_WEIGHT, thr_source)
    vt = Q[(~is_train) & (Q.split.isin(["val", "test"])) & (Q.qc_homogeneous | Q.qc_low_evidence)]
    add_dec(vt[vt.qc_homogeneous], "flag_only", "homogen_patch", "homogeneity", "homogeneity", cfg.HOMOGENEOUS_FRAC, 1.0, "samo oznaka (val/test se ne mijenja)")
    add_dec(vt[vt.qc_low_evidence], "flag_only", "slab_dokaz_o_ivicama_zgrada", "evid_ratio", "evid_ratio", low_evid_thr, 1.0, thr_source)

    DEC = pd.DataFrame(dec)
    DEC.to_csv(ctx.out / "cleaning_decisions.csv", index=False)
    ctx.manifest.register(ctx.out / "cleaning_decisions.csv", "svaka odluka sa razlogom, metrikom i pragom")

    # provjere
    assert len(DEC) > 0
    assert DEC[["decision", "reason", "metric", "threshold", "threshold_source"]].notna().all().all(), "svaka odluka mora imati razlog, metriku, prag"
    assert not ((DEC.split.isin(["val", "test"])) & (DEC.decision != "flag_only")).any(), "val/test smiju imati samo oznake"
    assert (Q.loc[Q.split.isin(["val", "test"]), "sample_weight"] == 1.0).all(), "val/test težine moraju biti 1"
    for s_ in SPLIT_NAMES:
        assert split_mask_hash(Q, s_, ctx.dirs["masks"]) == ctx.mask_hash_at_split[s_], f"maske skupa {s_} su promijenjene poslije splita"

    ctx.Q, ctx.is_train, ctx.low_evid_thr, ctx.thr_source = Q, is_train, low_evid_thr, thr_source
    ctx.tables["decisions"] = pd.crosstab([DEC.decision, DEC.reason], DEC.split)
    plots.qc_threshold(ctx, train_b)
    ctx.manifest.data["derived"]["qc"] = {"low_evidence_threshold": low_evid_thr, "threshold_source": thr_source, "youden_j": youden,
                                          "homogeneous_weight": cfg.HOMOGENEOUS_WEIGHT, "low_evidence_weight": cfg.LOW_EVIDENCE_WEIGHT}
    ctx.manifest.save()
