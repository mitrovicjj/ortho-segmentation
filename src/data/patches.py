"""Korak patches: mreža 640x640, stabilan ID i generisanje slika, maski i metrika po patchu."""
from __future__ import annotations

import hashlib
import json
import time

import h3
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi
from tqdm import tqdm

from src.config import IGNORE
from src.data import plots
from src.data.align import gradient_norm
from src.data.rasterize import build_tile
from src.provenance import sha256_file, write_json


def make_patch_id(hex_id, row, col):
    return f"{hex_id}_{int(row):06d}_{int(col):06d}"


def tile_center_latlon(ctx, rows, cols):
    cx = ctx.transform.c + (np.asarray(cols) + ctx.cfg.PATCH / 2) * ctx.res
    cy = ctx.transform.f - (np.asarray(rows) + ctx.cfg.PATCH / 2) * ctx.res
    lon_, lat_ = ctx.to4326.transform(cx, cy)
    return lat_, lon_


def tile_table(ctx):
    cfg = ctx.cfg
    tiles = pd.DataFrame(ctx.active_tiles, columns=["tile_i", "tile_j"])
    tiles["row"], tiles["col"] = tiles.tile_i * cfg.PATCH, tiles.tile_j * cfg.PATCH
    lat, lon = tile_center_latlon(ctx, tiles.row.values, tiles.col.values)
    tiles["hex_id"] = [h3.latlng_to_cell(la, lo, cfg.H3_RES) for la, lo in zip(lat, lon)]
    tiles["patch_id"] = [make_patch_id(h_, r_, c_) for h_, r_, c_ in zip(tiles.hex_id, tiles.row, tiles.col)]
    assert tiles.patch_id.is_unique, "ID patcha nije jedinstven"
    assert ((tiles.row % cfg.PATCH == 0) & (tiles.col % cfg.PATCH == 0)).all()
    return tiles


def boundary_evidence(rgb, msk, seed, min_building_px, patch):
    # dokaz o ivici zgrada: srednji gradijent duž granice zgrada u maski / isto na nasumično pomjerenim položajima
    bm = msk == 1
    if bm.sum() < min_building_px:
        return np.nan, np.nan, np.nan
    edge = bm & ~ndi.binary_erosion(bm, border_value=1)               # ivica patcha se ne računa kao granica zgrade
    ys, xs = np.nonzero(edge)
    if len(ys) == 0:
        return np.nan, np.nan, np.nan                                 # npr. zgrada preko cijelog patcha: nema granice
    rng = np.random.default_rng(seed)
    if len(ys) > 5000:
        keep = rng.choice(len(ys), 5000, replace=False)
        ys, xs = ys[keep], xs[keep]
    Gn = gradient_norm(rgb)
    obs = float(Gn[ys, xs].mean())
    nulls = []
    for _ in range(6):
        a, m_ = rng.uniform(0, 2 * np.pi), rng.uniform(40, 120)
        yy = np.clip(ys + int(round(m_ * np.sin(a))), 0, patch - 1)
        xx = np.clip(xs + int(round(m_ * np.cos(a))), 0, patch - 1)
        nulls.append(float(Gn[yy, xx].mean()))
    nul = float(np.mean(nulls))
    return obs, nul, obs / (nul + 1e-9)


def tile_signature(ctx):
    # potpis: sve što utiče na sadržaj slika i maski
    cfg = ctx.cfg
    sig = {"version": cfg.NOTEBOOK_VERSION, "layers": {k: sha256_file(ctx.dirs["layers"] / f"{k}.geojson") for k in ctx.layers},
           "exg_thr": ctx.exg_thr, "exg_on": cfg.UNMAPPED_GREEN_AS_IGNORE, "blob": cfg.MIN_GREEN_BLOB_PX, "patch": cfg.PATCH, "nodata": cfg.NODATA_MAX_FRAC,
           "active_tiles": len(ctx.active_tiles), "save_images": cfg.SAVE_IMAGES}
    if cfg.CLASS_REMAP is not None:                    # ključ se dodaje samo kad postoji, da potpis v2 ostane isti
        sig["class_remap"] = list(cfg.CLASS_REMAP)
    return hashlib.sha256(json.dumps(sig, sort_keys=True, default=str).encode()).hexdigest()


def _generate(ctx, tiles, signature, csv_path, sig_path):
    cfg = ctx.cfg
    recs = []
    t0 = time.time()
    with rasterio.open(ctx.ortho_path) as src:
        for t in tqdm(tiles.itertuples(index=False), total=len(tiles), desc="patchevi"):
            rgb, msk, nd, n_exg = build_tile(ctx, src, t.tile_i, t.tile_j)
            rec = dict(patch_id=t.patch_id, hex_id=t.hex_id, tile_i=t.tile_i, tile_j=t.tile_j, row=t.row, col=t.col, nodata_frac=nd)
            if nd > cfg.NODATA_MAX_FRAC:
                rec.update(valid=False, exclusion_reason="nodata", exclusion_metric="nodata_frac", exclusion_threshold=cfg.NODATA_MAX_FRAC)
                recs.append(rec)
                continue
            cnt_ = np.bincount(msk.ravel(), minlength=256)
            for c_ in range(cfg.N_CLASSES):
                rec[f"px_{c_}"] = int(cnt_[c_])
            rec["px_ignore"] = int(cnt_[IGNORE])
            rec["px_ignore_exg"] = int(n_exg)
            rec["homogeneity"] = float(cnt_[:cfg.N_CLASSES].max() / (cfg.PATCH * cfg.PATCH))
            rec["dominant_class"] = int(np.argmax(cnt_[:cfg.N_CLASSES]))
            obs, nul, ratio = boundary_evidence(rgb, msk, cfg.SEED * 1_000_003 + t.tile_i * 1009 + t.tile_j, cfg.MIN_BUILDING_PX_FOR_QC, cfg.PATCH)
            rec.update(evid_obs=obs, evid_null=nul, evid_ratio=ratio, valid=True, exclusion_reason="", exclusion_metric="", exclusion_threshold=np.nan)
            if cfg.SAVE_IMAGES:
                np.save(ctx.dirs["images"] / f"{t.patch_id}.npy", rgb)
            np.save(ctx.dirs["masks"] / f"{t.patch_id}.npy", msk)
            recs.append(rec)
    pa = pd.DataFrame(recs)
    pa.to_csv(csv_path, index=False)
    ctx.manifest.register(csv_path, "sve aktivne prozore sa metrikama")
    # zaostali fajlovi iz ranijeg izvršavanja (ID-jevi koji više ne postoje) se uklanjaju da skup ostane konzistentan
    keep_ids = set(pa.loc[pa["valid"].astype(bool), "patch_id"])
    n_stale = 0
    for d_ in (ctx.dirs["images"], ctx.dirs["masks"]):
        for f_ in d_.glob("*.npy"):
            if f_.stem not in keep_ids:
                f_.unlink()
                n_stale += 1
    write_json({"sha256": signature}, sig_path)
    print(f"generisano za {(time.time() - t0) / 60:.1f} min; uklonjeno zaostalih fajlova: {n_stale}")


def run(ctx):
    cfg = ctx.cfg
    tiles = tile_table(ctx)
    csv_path, sig_path = ctx.out / "patches_all.csv", ctx.out / "tiles_signature.json"
    ctx.tile_sig = tile_signature(ctx)
    reuse = (csv_path.exists() and sig_path.exists() and not cfg.FORCE_REBUILD_TILES
             and json.loads(sig_path.read_text(encoding="utf-8")).get("sha256") == ctx.tile_sig)
    if not reuse:
        _generate(ctx, tiles, ctx.tile_sig, csv_path, sig_path)
    # tabela se uvijek čita sa diska, da novo generisanje i ponovno korištenje daju iste tipove i iste decimale
    pa = pd.read_csv(csv_path)
    assert set(pa.patch_id) == set(tiles.patch_id) and "px_ignore_exg" in pa.columns
    pa["valid"] = pa["valid"].astype(bool)
    ctx.pa = pa

    cov = {"grid_tiles_total": ctx.n_rows * ctx.n_cols, "active_tiles": len(pa), "valid_tiles": int(pa.valid.sum()), "excluded_nodata": int((~pa.valid).sum()),
           "dropped_remainder_px_x": ctx.dropped_px_x, "dropped_remainder_px_y": ctx.dropped_px_y,
           "raster_area_covered_by_valid_tiles": float(pa.valid.sum() * cfg.PATCH * cfg.PATCH / (ctx.width * ctx.height)), "debug_mode": bool(cfg.DEBUG_MAX_TILES)}
    write_json(cov, ctx.out / "coverage.json")
    ctx.manifest.register(ctx.out / "coverage.json")

    # provjere
    v0 = pa[pa.valid]
    assert pa.patch_id.is_unique and len(v0) > 0
    assert list(pa.patch_id) == [make_patch_id(h_, r_, c_) for h_, r_, c_ in zip(pa.hex_id, pa.row, pa.col)], "ID nije funkcija (hex, red, kolona)"
    lat, lon = tile_center_latlon(ctx, pa.row.values, pa.col.values)
    assert all(h3.latlng_to_cell(la, lo, cfg.H3_RES) == h_ for la, lo, h_ in zip(lat, lon, pa.hex_id)), "hex ID se ne poklapa sa centrom prozora"
    assert all((ctx.dirs["masks"] / f"{p}.npy").exists() for p in v0.patch_id.head(50)), "nedostaju maske"
    m0 = np.load(ctx.dirs["masks"] / f"{v0.patch_id.iloc[0]}.npy")
    assert m0.shape == (cfg.PATCH, cfg.PATCH) and m0.dtype == np.uint8 and set(np.unique(m0)) <= {*range(cfg.N_CLASSES), IGNORE}
    assert len(list(ctx.dirs["masks"].glob("*.npy"))) == len(v0), "broj maski na disku ne odgovara broju valjanih prozora"

    # udio ignore po razlogu
    total = len(v0) * cfg.PATCH * cfg.PATCH
    ign_exg = float(v0.px_ignore_exg.sum())
    ign_other = float(v0.px_ignore.sum() - ign_exg)
    bg_before = float(v0.px_0.sum() + ign_exg)
    ctx.ign_tab = pd.DataFrame({"% piksela": {
        "ignore ukupno": 100 * v0.px_ignore.sum() / total, "  od toga ExG (nemapirano zelenilo)": 100 * ign_exg / total,
        "  od toga ostalo (šum zgrade, staze, tokovi, močvare)": 100 * ign_other / total,
        "background (konačno)": 100 * v0.px_0.sum() / total, "background prije ExG pravila": 100 * bg_before / total}}).round(2)
    plots.patch_overview(ctx, v0)
    d = ctx.manifest.data["derived"]
    d["coverage"] = cov
    d["ignore_breakdown_pct"] = ctx.ign_tab["% piksela"].to_dict()
    d["tile_signature"] = ctx.tile_sig
    ctx.manifest.save()
