"""
filter_mixed_patches_grid.py

Builds patch_index_grid.gpkg but excludes "trivial" single-class patches
(e.g. 95%+ pure water, pure vegetation) so QC review focuses on patches
with class boundaries, where OSM/orthophoto mismatches actually occur.

Usage:
    python filter_mixed_patches_grid.py                    # default threshold 95%
    python filter_mixed_patches_grid.py --threshold 90
    python filter_mixed_patches_grid.py --sample-trivial 20  # also keep a random
                                                              # sample of trivial
                                                              # patches for spot-checks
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
GRID_MIXED_GPKG = QGIS_DIR / "patch_index_grid_mixed.gpkg"

PATCH_SIZE = 640
CLASS_NAMES = {0: "background", 1: "building", 2: "vegetation", 3: "road", 4: "water"}


def build_grid(df: pd.DataFrame, crs, ortho_transform) -> gpd.GeoDataFrame:
    geoms = []
    for _, row in df.iterrows():
        window = Window(int(row["col"]), int(row["row"]), PATCH_SIZE, PATCH_SIZE)
        patch_transform = rasterio.windows.transform(window, ortho_transform)
        left, bottom, right, top = array_bounds(PATCH_SIZE, PATCH_SIZE, patch_transform)
        geoms.append(box(left, bottom, right, top))
    return gpd.GeoDataFrame(df.copy(), geometry=geoms, crs=crs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=95.0,
                     help="a patch is 'trivial' if any single class exceeds this pct")
    ap.add_argument("--sample-trivial", type=int, default=0,
                     help="also include N randomly sampled trivial patches for spot-checks")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    QGIS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_CSV, dtype={"patch_id": str})
    total = PATCH_SIZE * PATCH_SIZE

    for cid, name in CLASS_NAMES.items():
        df[f"{name}_pct"] = df[f"{name}_pixels"] / total * 100

    pct_cols = [f"{name}_pct" for name in CLASS_NAMES.values()]
    df["max_class_pct"] = df[pct_cols].max(axis=1)
    df["dominant_class"] = df[pct_cols].idxmax(axis=1).str.replace("_pct", "", regex=False)

    is_trivial = df["max_class_pct"] >= args.threshold
    mixed = df[~is_trivial].copy()
    trivial = df[is_trivial].copy()

    print(f"Total patches:      {len(df)}")
    print(f"Mixed (informative): {len(mixed)}")
    print(f"Trivial (>{args.threshold:.0f}% single class): {len(trivial)}")
    print(trivial.groupby("dominant_class").size())

    if args.sample_trivial > 0 and len(trivial) > 0:
        n = min(args.sample_trivial, len(trivial))
        sampled_trivial = trivial.sample(n=n, random_state=args.seed)
        print(f"\nAdding {n} randomly sampled trivial patches for spot-checks.")
        final_df = pd.concat([mixed, sampled_trivial], ignore_index=True)
    else:
        final_df = mixed

    with rasterio.open(ORTHO_PATH) as src:
        crs = src.crs
        ortho_transform = src.transform

    grid = build_grid(final_df, crs, ortho_transform)
    grid.to_file(GRID_MIXED_GPKG, driver="GPKG")
    print(f"\n[OK] {GRID_MIXED_GPKG} ({len(grid)} patches)")


if __name__ == "__main__":
    main()
