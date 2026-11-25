"""Korak rasterize: kompozicija višeklasne maske, prag ExG za nemapirano zelenilo i generisanje jednog patcha.

Prioritet pri preklapanju: water > building > road > vegetation > background. Most pobjeđuje vodu, a ignore se
postavlja samo preko piksela koji bi inače bili background ili vegetation. Maska se uvijek gradi u 5 OSM klasa;
ako konfiguracija ima `CLASS_REMAP` (v3), klase se na kraju preslikavaju u klase skupa.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from rasterio import windows as rwin
from rasterio.features import rasterize as rio_rasterize
from rasterio.windows import Window
from scipy import ndimage as ndi
from shapely.geometry import box
from tqdm import tqdm

from src.config import IGNORE
from src.data import plots
from src.data.align import read_rgb


def raster_bool(geoms, tr, shape):
    shapes = [(g, 1) for g in geoms if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros(shape, bool)
    return rio_rasterize(shapes, out_shape=shape, transform=tr, fill=0, all_touched=False, dtype="uint8").astype(bool)


def compose_mask(sub, tr, shape):
    # sub: rječnik {sloj: GeoDataFrame} sa objektima koji sijeku prozor; redoslijed upisa = rastući prioritet
    mask = np.zeros(shape, np.uint8)
    mask[raster_bool(sub["vegetation"].geometry, tr, shape)] = 2
    roads = sub["roads"]
    mask[raster_bool(roads[~roads["is_bridge"]].geometry, tr, shape)] = 3
    mask[raster_bool(sub["buildings"].geometry, tr, shape)] = 1
    mask[raster_bool(sub["water"].geometry, tr, shape)] = 4
    br = raster_bool(roads[roads["is_bridge"]].geometry, tr, shape)          # most preko vode
    mask[br & (mask != 1)] = 3
    ign = raster_bool(sub["ignore"].geometry, tr, shape)                      # ignore samo preko background i vegetation
    mask[ign & ((mask == 0) | (mask == 2))] = IGNORE
    return mask


def exg_index(rgb):
    f = rgb.astype(np.float32)
    return (2 * f[..., 1] - f[..., 0] - f[..., 2]) / (f.sum(axis=2) + 1e-6)


def apply_unmapped_green(mask, rgb, thr, min_blob_px):
    # background piksele koji su vizuelno zeleni (ExG >= thr) postavlja u ignore; vraća (maska, broj dodanih ignore piksela)
    g = (mask == 0) & (exg_index(rgb) >= thr)
    g = ndi.binary_opening(g, structure=np.ones((3, 3), bool))                 # ukloni usamljene piksele
    lab, n = ndi.label(g)
    if n:                                                                       # ukloni regije manje od min_blob_px
        small = np.bincount(lab.ravel()) < min_blob_px
        small[0] = False
        g = g & ~small[lab]
    out = mask.copy()
    out[g] = IGNORE
    return out, int(g.sum())


def remap_classes(mask, remap):
    # OSM klase iz compose_mask -> klase skupa; ignore (255) ostaje ignore
    lut = np.arange(256, dtype=np.uint8)
    lut[:len(remap)] = remap
    return lut[mask]


def layers_in_box(layers, bbox_geom):
    return {k: g.iloc[g.sindex.query(bbox_geom, predicate="intersects")] for k, g in layers.items()}


def tile_mask(ctx, i, j):
    patch = ctx.cfg.PATCH
    win = Window(j * patch, i * patch, patch, patch)
    return compose_mask(layers_in_box(ctx.layers, box(*rwin.bounds(win, ctx.transform))), rwin.transform(win, ctx.transform), (patch, patch))


def build_tile(ctx, src, i, j):
    # jedan patch: RGB i maska (sa ExG ignore ako je uključen); vraća (rgb, maska, nodata_frac, broj_ExG_ignore_piksela)
    patch = ctx.cfg.PATCH
    rgb = read_rgb(src, i * patch, j * patch, patch, patch)
    nodata_frac = float((rgb.sum(axis=2) == 0).mean())
    msk = tile_mask(ctx, i, j)
    n_exg = 0
    if ctx.exg_thr is not None:
        msk, n_exg = apply_unmapped_green(msk, rgb, ctx.exg_thr, ctx.cfg.MIN_GREEN_BLOB_PX)
    if ctx.cfg.CLASS_REMAP is not None:                 # poslije ExG pravila, koje radi nad OSM klasama
        msk = remap_classes(msk, ctx.cfg.CLASS_REMAP)
    return rgb, msk, nodata_frac, n_exg


def derive_exg_threshold(ctx):
    # prag se izvodi iz negativnih primjera: zgrade i putevi su nepropusne površine koje nisu zelene
    cfg = ctx.cfg
    rng_e = np.random.default_rng(cfg.SEED + 8)
    sample_tiles = [ctx.active_tiles[k] for k in rng_e.permutation(len(ctx.active_tiles))[:cfg.EXG_SAMPLE_TILES]]
    ex_veg, ex_bg, ex_imp = [], [], []
    with rasterio.open(ctx.ortho_path) as src:
        for (i, j) in tqdm(sample_tiles, desc="ExG uzorak"):
            rgb = read_rgb(src, i * cfg.PATCH, j * cfg.PATCH, cfg.PATCH, cfg.PATCH)
            if (rgb.sum(axis=2) == 0).mean() > cfg.NODATA_MAX_FRAC:
                continue
            msk = tile_mask(ctx, i, j)
            e = exg_index(rgb)
            for lst, cond in ((ex_veg, msk == 2), (ex_bg, msk == 0), (ex_imp, (msk == 1) | (msk == 3))):
                v_ = e[cond]
                if v_.size:
                    lst.append(rng_e.choice(v_, size=min(20000, v_.size), replace=False))
    ex_veg, ex_bg, ex_imp = (np.concatenate(x) if x else np.array([0.0]) for x in (ex_veg, ex_bg, ex_imp))
    assert ex_veg.size > 1000 and ex_imp.size > 1000, "premalo piksela u uzorku za izvođenje ExG praga"
    rows = []
    for fpr in (0.005, 0.01, 0.02, 0.05):
        thr_ = float(np.percentile(ex_imp, 100 * (1 - fpr)))
        rows.append(dict(FPR_zgrade_i_putevi=fpr, ExG_prag=round(thr_, 4), TPR_OSM_vegetacija=round(float((ex_veg >= thr_).mean()), 3),
                         udio_background_iznad_praga=round(float((ex_bg >= thr_).mean()), 3)))
    ctx.exg_thr = float(np.percentile(ex_imp, 100 * (1 - cfg.EXG_FPR)))
    ctx.manifest.data["derived"]["exg_threshold"] = dict(
        threshold=ctx.exg_thr, target_fpr_on_impervious=cfg.EXG_FPR, tpr_osm_vegetation=float((ex_veg >= ctx.exg_thr).mean()),
        background_share_above=float((ex_bg >= ctx.exg_thr).mean()), n_tiles=len(sample_tiles), operating_points=rows, min_blob_px=cfg.MIN_GREEN_BLOB_PX)
    ctx.tables["exg_operating_points"] = pd.DataFrame(rows)
    plots.exg(ctx, ex_veg, ex_bg, ex_imp)


def run(ctx):
    ctx.exg_thr = None
    if ctx.cfg.UNMAPPED_GREEN_AS_IGNORE:
        derive_exg_threshold(ctx)
    ctx.manifest.save()
    plots.mask_examples(ctx)
