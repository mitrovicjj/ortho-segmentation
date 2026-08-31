"""
export_patches_to_qgis.py

Converts .npy RGB/mask patches into georeferenced GeoTIFFs and builds a
vector index grid (patch footprints + metadata) so it can be
opened in QGIS, overlaid on the original .tif + OSM layers.

Usage:
    python export_patches_to_qgis.py                # export everything
    python export_patches_to_qgis.py --ids 00017 00083 00451
    python export_patches_to_qgis.py --split val
    python export_patches_to_qgis.py --only-grid     # just the index grid, no rasters
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.transform import array_bounds
from shapely.geometry import box

DATA_DIR = Path("data")
ORTHO_PATH = DATA_DIR / "campus.tif"
PATCHES_DIR = DATA_DIR / "patches"
DATASET_CSV = PATCHES_DIR / "dataset.csv"

QGIS_DIR = PATCHES_DIR / "qgis_export"
QGIS_RGB_DIR = QGIS_DIR / "rgb_tif"
QGIS_MASK_DIR = QGIS_DIR / "mask_tif"
GRID_GPKG = QGIS_DIR / "patch_index_grid.gpkg"

PATCH_SIZE = 640

CLASS_NAMES = {0: "background", 1: "building", 2: "vegetation", 3: "road", 4: "water"}


def build_index_grid(df: pd.DataFrame, crs) -> gpd.GeoDataFrame:
    """One polygon per patch, in orthophoto CRS, with full metadata as attributes."""
    with rasterio.open(ORTHO_PATH) as src:
        ortho_transform = src.transform

    geoms = []
    for _, row in df.iterrows():
        window = Window(int(row["col"]), int(row["row"]), PATCH_SIZE, PATCH_SIZE)
        patch_transform = rasterio.windows.transform(window, ortho_transform)
        left, bottom, right, top = array_bounds(PATCH_SIZE, PATCH_SIZE, patch_transform)
        geoms.append(box(left, bottom, right, top))

    grid = gpd.GeoDataFrame(df.copy(), geometry=geoms, crs=crs)

    total = PATCH_SIZE * PATCH_SIZE
    for cid, name in CLASS_NAMES.items():
        col = f"{name}_pixels"
        if col in grid.columns:
            grid[f"{name}_pct"] = (grid[col] / total * 100).round(2)

    return grid


def export_raster_patch(patch_id: str, row_off: int, col_off: int, npy_path: Path,
                         out_path: Path, ortho_transform, crs, bands: int):
    arr = np.load(npy_path)
    window = Window(col_off, row_off, PATCH_SIZE, PATCH_SIZE)
    patch_transform = rasterio.windows.transform(window, ortho_transform)

    if bands == 3:
        data = np.moveaxis(arr, -1, 0)  # (H,W,3) -> (3,H,W)
        dtype = data.dtype
    else:
        data = arr[np.newaxis, :, :]  # (H,W) -> (1,H,W)
        dtype = data.dtype

    with rasterio.open(
        out_path, "w", driver="GTiff",
        height=PATCH_SIZE, width=PATCH_SIZE, count=bands,
        dtype=dtype, crs=crs, transform=patch_transform,
        compress="deflate",
    ) as dst:
        dst.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=None, help="specific patch_id values, e.g. 00017 00083")
    ap.add_argument("--split", choices=["train", "val"], default=None)
    ap.add_argument("--only-grid", action="store_true", help="skip GeoTIFF export, only build index grid")
    args = ap.parse_args()

    QGIS_RGB_DIR.mkdir(parents=True, exist_ok=True)
    QGIS_MASK_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_CSV, dtype={"patch_id": str})

    if args.ids:
        df = df[df["patch_id"].isin(args.ids)]
    if args.split:
        df = df[df["split"] == args.split]

    if df.empty:
        print("No patches match the given filters.")
        return

    with rasterio.open(ORTHO_PATH) as src:
        crs = src.crs
        ortho_transform = src.transform

    print(f"Building index grid for {len(df)} patches...")
    grid = build_index_grid(df, crs)
    grid.to_file(GRID_GPKG, driver="GPKG")
    print(f"  [OK] {GRID_GPKG}")

    if args.only_grid:
        print("Skipping raster export (--only-grid).")
        return

    print(f"Exporting {len(df)} RGB + mask patches to GeoTIFF...")
    for _, row in df.iterrows():
        pid = row["patch_id"]
        row_off, col_off = int(row["row"]), int(row["col"])

        rgb_npy = PATCHES_DIR / row["rgb_file"]
        mask_npy = PATCHES_DIR / row["mask_file"]

        export_raster_patch(
            pid, row_off, col_off, rgb_npy,
            QGIS_RGB_DIR / f"patch_{pid}_rgb.tif",
            ortho_transform, crs, bands=3,
        )
        export_raster_patch(
            pid, row_off, col_off, mask_npy,
            QGIS_MASK_DIR / f"patch_{pid}_mask.tif",
            ortho_transform, crs, bands=1,
        )

    print(f"  [OK] RGB GeoTIFFs  -> {QGIS_RGB_DIR}")
    print(f"  [OK] Mask GeoTIFFs -> {QGIS_MASK_DIR}")
    print("\nIn QGIS: load campus.tif + patch_index_grid.gpkg first.")
    print("Click any polygon to see patch_id/split/class pixel %% before opening the raster.")
    print("Then drag in the matching patch_XXXXX_rgb.tif / _mask.tif to inspect that spot in detail.")


if __name__ == "__main__":
    main()
