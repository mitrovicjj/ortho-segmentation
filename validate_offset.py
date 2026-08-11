from pathlib import Path
import random

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import box
from tqdm import tqdm


RASTER_PATH = Path("campus.tif")
BUILDINGS_PATH = Path("data/processed/buildings.geojson")

PATCH_SIZE = 640
N_PATCHES = 50
CANNY_T1 = 50
CANNY_T2 = 150
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def sample_windows(width, height, patch_size, n):
    windows = []
    for _ in range(n):
        col_off = random.randint(0, width - patch_size)
        row_off = random.randint(0, height - patch_size)
        windows.append(Window(col_off, row_off, patch_size, patch_size))
    return windows


def boundary_to_mask_distance(boundary_mask, edge_mask):
    ys, xs = np.where(boundary_mask > 0)
    if len(xs) == 0:
        return np.nan

    edge_yx = np.column_stack(np.where(edge_mask > 0))
    if len(edge_yx) == 0:
        return np.nan

    dist = []
    for y, x in zip(ys, xs):
        d = np.sqrt(((edge_yx[:, 0] - y) ** 2) + ((edge_yx[:, 1] - x) ** 2)).min()
        dist.append(d)
    return float(np.mean(dist))


with rasterio.open(RASTER_PATH) as src:
    crs = src.crs
    buildings = gpd.read_file(BUILDINGS_PATH).to_crs(crs)
    buildings = buildings[buildings.geometry.notna()].copy()
    buildings = buildings[buildings.is_valid].copy()

    windows = sample_windows(src.width, src.height, PATCH_SIZE, N_PATCHES)

    all_distances = []

    for i, window in enumerate(tqdm(windows, desc="Validating patches"), start=1):
        img = src.read(window=window)
        img = np.moveaxis(img, 0, -1)

        if img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img[:, :, 0]

        edges = cv2.Canny(gray, CANNY_T1, CANNY_T2)

        patch_bounds = rasterio.windows.bounds(window, src.transform)
        patch_geom = box(*patch_bounds)

        subset = buildings[buildings.intersects(patch_geom)].copy()
        if subset.empty:
            continue

        subset["geometry"] = subset.geometry.intersection(patch_geom)

        local_transform = src.window_transform(window)
        shapes = [(geom, 1) for geom in subset.geometry if not geom.is_empty]

        if not shapes:
            continue

        mask = rasterize(
            shapes=shapes,
            out_shape=(PATCH_SIZE, PATCH_SIZE),
            transform=local_transform,
            fill=0,
            default_value=1,
            all_touched=False,
            dtype="uint8",
        )

        boundary_mask = mask.astype(np.uint8)
        boundary_mask = boundary_mask ^ cv2.erode(boundary_mask, np.ones((3, 3), np.uint8), iterations=1)

        mean_dist = boundary_to_mask_distance(boundary_mask, edges)
        print(f"[{i:02d}] buildings={len(subset):4d}  mean_dist_px={mean_dist}")

        if not np.isnan(mean_dist):
            all_distances.append(mean_dist)

    print("\n=== SUMMARY ===")
    print("Valid patches:", len(all_distances))
    if all_distances:
        print("Mean distance (px):", float(np.mean(all_distances)))
        print("Median distance (px):", float(np.median(all_distances)))
        print("95th percentile (px):", float(np.percentile(all_distances, 95)))