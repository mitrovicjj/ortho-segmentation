"""Korak ortho: čitanje ortofota, provjera CRS-a i globalna mreža patcheva."""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.warp import transform_bounds

from src.provenance import sha256_file


def run(ctx):
    cfg = ctx.cfg
    assert ctx.ortho_path.exists(), f"Ortofoto ne postoji: {ctx.ortho_path}"
    with rasterio.open(ctx.ortho_path) as src:
        ctx.raster_crs, ctx.transform = src.crs, src.transform
        ctx.width, ctx.height, bands, dtype = src.width, src.height, src.count, src.dtypes[0]
        res_x, res_y = src.res
        ctx.bounds = src.bounds
    ctx.res = float(res_x)                    # metara po pikselu

    # provjere ulaza: padaju ako ortofoto nije kakav očekujemo
    assert ctx.raster_crs is not None, "Ortofoto nema CRS"
    assert ctx.raster_crs.is_projected, "CRS mora biti projektovan (metri)"
    assert ctx.raster_crs.to_string() == cfg.EXPECTED_CRS, f"Neočekivan CRS: {ctx.raster_crs} (očekivano {cfg.EXPECTED_CRS})"
    assert abs(res_x - res_y) < 1e-9, "Pikseli nisu kvadratni"
    assert abs(ctx.res - 0.1) < 1e-6, f"Rezolucija nije 10 cm/px: {ctx.res}"
    assert bands >= 3 and dtype == "uint8", f"Očekivan RGB uint8, dobijeno {bands} kanala, {dtype}"
    ctx.px_area_m2 = ctx.res * ctx.res

    # povratna transformacija CRS -> 4326 -> CRS
    ctx.to4326 = Transformer.from_crs(ctx.raster_crs, "EPSG:4326", always_xy=True)
    from4326 = Transformer.from_crs("EPSG:4326", ctx.raster_crs, always_xy=True)
    b = ctx.bounds
    corners = np.array([[b.left, b.bottom], [b.left, b.top], [b.right, b.bottom], [b.right, b.top],
                        [(b.left + b.right) / 2, (b.bottom + b.top) / 2]])
    lon, lat = ctx.to4326.transform(corners[:, 0], corners[:, 1])
    x2, y2 = from4326.transform(lon, lat)
    roundtrip_err_m = float(np.hypot(x2 - corners[:, 0], y2 - corners[:, 1]).max())
    assert roundtrip_err_m < 0.01, f"Povratna transformacija CRS griješi {roundtrip_err_m:.4f} m"

    ctx.bbox_4326 = transform_bounds(ctx.raster_crs, "EPSG:4326", *b)     # (west, south, east, north) za OSM upit

    # globalna mreža patcheva, usidrena na gornji lijevi ugao rastera
    ctx.n_rows, ctx.n_cols = ctx.height // cfg.PATCH, ctx.width // cfg.PATCH
    ctx.dropped_px_x, ctx.dropped_px_y = ctx.width - ctx.n_cols * cfg.PATCH, ctx.height - ctx.n_rows * cfg.PATCH

    ctx.tables["ortho"] = pd.Series({
        "fajl": ctx.ortho_path.name, "CRS": ctx.raster_crs.to_string(), "širina x visina (px)": f"{ctx.width} x {ctx.height}",
        "rezolucija (m/px)": ctx.res, "površina (km²)": round(ctx.width * ctx.height * ctx.px_area_m2 / 1e6, 3),
        "povratna greška CRS (m)": round(roundtrip_err_m, 6),
        "mreža patcheva (redova x kolona)": f"{ctx.n_rows} x {ctx.n_cols} = {ctx.n_rows * ctx.n_cols}",
        "odbačeni ostatak uz ivicu (px, x / y)": f"{ctx.dropped_px_x} / {ctx.dropped_px_y}"}).to_frame("vrijednost")

    m = ctx.manifest
    m.data["inputs"]["campus.tif"] = {"path": str(ctx.ortho_path), "sha256": sha256_file(ctx.ortho_path), "bytes": ctx.ortho_path.stat().st_size,
                                      "crs": ctx.raster_crs.to_string(), "size_px": [ctx.width, ctx.height], "res_m": ctx.res}
    m.data["derived"]["crs_roundtrip_error_m"] = roundtrip_err_m
    m.save()
