"""
export_for_sam.py  (RUN LOCALLY)

Prepares a lightweight export package for SAM2 triage:
- for every patch that contains at least one building, saves the RGB patch as PNG
- recomputes which OSM buildings intersect that patch and their local pixel bbox
- rasterizes a per-building binary mask for later IoU comparison
- writes metadata.csv describing everything, ready to zip and upload to Colab/Drive

Usage:
    python export_for_sam.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from shapely.geometry import box
from PIL import Image

DATA_DIR = Path("data")
ORTHO_PATH = DATA_DIR / "campus.tif"
PATCHES_DIR = DATA_DIR / "patches"
DATASET_CSV = PATCHES_DIR / "dataset.csv"
BUILDINGS_PATH = DATA_DIR / "processed" / "buildings.geojson"

EXPORT_DIR = PATCHES_DIR / "sam_export"
EXPORT_IMG_DIR = EXPORT_DIR / "images"
EXPORT_MASK_DIR = EXPORT_DIR / "building_masks"
METADATA_CSV = EXPORT_DIR / "metadata.csv"

PATCH_SIZE = 640

# Box margin za SAM2 box prompt.
# Vrijednost je izmjerena medijana iz Canny edge validation koraka: izmjerena medijana
# OSM-vs-ortofoto pomak je 9.8 px na GSD 0.1 m/px, uz global_shift_accepted = False
# (pomak je lokalan/po objektu, ne sistemska translacija cele maske - zato
# koristimo margin po box-u, a ne globalnu CRS korekciju).

GSD = 0.1  # m/px
MEASURED_MEDIAN_OFFSET_PX = 9.8  # iz Canny validacije
SAFETY_FACTOR = 1.3  # pokriva patcheve iznad medijane, ne samo tipican slucaj
BOX_MARGIN_PX = round(MEASURED_MEDIAN_OFFSET_PX * SAFETY_FACTOR)  # = 13 px


def main():
    EXPORT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_MASK_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_CSV, dtype={"patch_id": str})
    df = df[df["building_pixels"] > 0].reset_index(drop=True)
    print(f"Patches containing buildings: {len(df)}")
    print(f"Box margin used: {BOX_MARGIN_PX} px (derived from measured median offset {MEASURED_MEDIAN_OFFSET_PX} px x {SAFETY_FACTOR})")

    buildings = gpd.read_file(BUILDINGS_PATH)

    with rasterio.open(ORTHO_PATH) as src:
        crs = src.crs
        ortho_transform = src.transform
        if buildings.crs != crs:
            buildings = buildings.to_crs(crs)

        rows_out = []
        for _, row in df.iterrows():
            pid = row["patch_id"]
            row_off, col_off = int(row["row"]), int(row["col"])
            window = Window(col_off, row_off, PATCH_SIZE, PATCH_SIZE)
            patch_transform = rasterio.windows.transform(window, ortho_transform)
            patch_bounds = rasterio.windows.bounds(window, ortho_transform)
            patch_geom = box(*patch_bounds)

            b_patch = buildings[buildings.intersects(patch_geom)]
            if b_patch.empty:
                continue

            rgb_npy = PATCHES_DIR / row["rgb_file"]
            rgb = np.load(rgb_npy)
            img_path = EXPORT_IMG_DIR / f"patch_{pid}.png"
            Image.fromarray(rgb.astype(np.uint8)).save(img_path)

            inv_transform = ~patch_transform

            for b_idx, geom in enumerate(b_patch.geometry):
                minx, miny, maxx, maxy = geom.bounds
                col_min, row_max = inv_transform * (minx, miny)
                col_max, row_min = inv_transform * (maxx, maxy)

                col_min = max(0, int(col_min) - BOX_MARGIN_PX)
                row_min = max(0, int(row_min) - BOX_MARGIN_PX)
                col_max = min(PATCH_SIZE, int(col_max) + BOX_MARGIN_PX)
                row_max = min(PATCH_SIZE, int(row_max) + BOX_MARGIN_PX)

                if col_max <= col_min or row_max <= row_min:
                    continue

                single_mask = rasterize(
                    [(geom, 1)], out_shape=(PATCH_SIZE, PATCH_SIZE),
                    transform=patch_transform, fill=0, all_touched=True, dtype=np.uint8,
                )
                mask_file = f"patch_{pid}_b{b_idx}.npy"
                np.save(EXPORT_MASK_DIR / mask_file, single_mask)

                rows_out.append({
                    "patch_id": pid,
                    "building_idx": b_idx,
                    "image_file": f"images/patch_{pid}.png",
                    "mask_file": f"building_masks/{mask_file}",
                    "box_col_min": col_min, "box_row_min": row_min,
                    "box_col_max": col_max, "box_row_max": row_max,
                })

    meta_df = pd.DataFrame(rows_out)
    meta_df.to_csv(METADATA_CSV, index=False)
    print(f"[OK] {METADATA_CSV} ({len(meta_df)} building instances across {meta_df['patch_id'].nunique()} patches)")
    print(f"Now zip the folder: {EXPORT_DIR} and upload to Google Drive / Colab.")


if __name__ == "__main__":
    main()