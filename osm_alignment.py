from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box


ORTHO = Path(r"campus.tif")
BUILDINGS = Path(r"data\processed\buildings.geojson")
OUTPUT = Path(r"data\alignment_output")

N_PATCHES = 10
PATCH_SIZE = 640
SEED = 42
CANNY_LOW = 50
CANNY_HIGH = 150
BOUNDARY_BUFFER_PX = 20
SEARCH_RADIUS_PX = 30

OUTPUT.mkdir(parents=True, exist_ok=True)


def to_uint8(array):
    array = np.nan_to_num(array).astype(np.float32)
    lo, hi = np.percentile(array, [2, 98])
    if hi <= lo:
        return np.zeros(array.shape, dtype=np.uint8)
    return np.clip((array - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def shift_mask(mask, dx, dy):
    out = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx) if dx >= 0 else w
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy) if dy >= 0 else h

    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    dst_x1 = dst_x0 + max(0, src_x1 - src_x0)
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)

    if dst_x1 > dst_x0 and dst_y1 > dst_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]

    return out


with rasterio.open(ORTHO) as src:
    if src.count < 3:
        raise ValueError("campus.tif mora imati najmanje 3 kanala za RGB obradu.")

    raster_crs = src.crs
    raster_bounds = box(*src.bounds)
    pixel_x, pixel_y = src.res

    if abs(pixel_x - pixel_y) > 1e-6:
        raise ValueError("Ortofoto nema kvadratne piksele.")

    resolution = float(pixel_x)
    width = src.width
    height = src.height

    if width < PATCH_SIZE or height < PATCH_SIZE:
        raise ValueError("Ortofoto je manji od 640x640 piksela.")

    rng = np.random.default_rng(SEED)
    max_col = width - PATCH_SIZE
    max_row = height - PATCH_SIZE
    max_unique = (max_col + 1) * (max_row + 1)
    target_count = min(N_PATCHES, max_unique)

    positions = set()
    while len(positions) < target_count:
        row = int(rng.integers(0, max_row + 1))
        col = int(rng.integers(0, max_col + 1))
        positions.add((row, col))

    patches = list(enumerate(sorted(positions)))

buildings = gpd.read_file(BUILDINGS)
if buildings.crs is None:
    raise ValueError("Building layer nema definisan CRS.")
buildings = buildings.to_crs(raster_crs)
buildings = buildings[buildings.geometry.notna() & ~buildings.geometry.is_empty].copy()

rows = []

with rasterio.open(ORTHO) as src:
    for patch_id, (row, col) in patches:
        window = Window(col, row, PATCH_SIZE, PATCH_SIZE)
        win_transform = src.window_transform(window)
        local_bounds = box(*rasterio.windows.bounds(window, src.transform))

        image = src.read([1, 2, 3], window=window)
        rgb = np.moveaxis(image, 0, -1)
        rgb = to_uint8(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        canny = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH) > 0

        selected = buildings[buildings.intersects(local_bounds)]

        base = {
            "patch": patch_id,
            "row": row,
            "col": col,
            "n_buildings": len(selected),
            "n_edges": 0,
            "mean_px": np.nan,
            "median_px": np.nan,
            "p95_px": np.nan,
            "best_dx": np.nan,
            "best_dy": np.nan,
            "best_mean_px": np.nan,
            "mean_m": np.nan,
            "best_mean_m": np.nan,
            "status": "NO_BUILDINGS",
        }

        if selected.empty:
            rows.append(base)
            continue

        boundary_shapes = [
            (geom.boundary, 1)
            for geom in selected.geometry
            if not geom.is_empty
        ]

        boundary = rasterize(
            boundary_shapes,
            out_shape=(PATCH_SIZE, PATCH_SIZE),
            transform=win_transform,
            fill=0,
            all_touched=True,
        ).astype(bool)

        if not boundary.any():
            base["status"] = "NO_BOUNDARY_PIXELS"
            rows.append(base)
            continue

        distance = distance_transform_edt(~boundary)
        relevant_edges = canny & (distance <= BOUNDARY_BUFFER_PX)
        values = distance[relevant_edges]

        if values.size == 0:
            base["status"] = "NO_RELEVANT_EDGES"
            rows.append(base)
            continue

        best_mean = float(values.mean())
        best_dx = 0
        best_dy = 0

        for dy in range(-SEARCH_RADIUS_PX, SEARCH_RADIUS_PX + 1):
            for dx in range(-SEARCH_RADIUS_PX, SEARCH_RADIUS_PX + 1):
                shifted_boundary = shift_mask(boundary, dx, dy)
                if not shifted_boundary.any():
                    continue

                shifted_distance = distance_transform_edt(~shifted_boundary)
                shifted_edges = canny & (shifted_distance <= BOUNDARY_BUFFER_PX)

                if shifted_edges.any():
                    score = float(shifted_distance[shifted_edges].mean())
                    if score < best_mean:
                        best_mean = score
                        best_dx = dx
                        best_dy = dy

        base.update(
            {
                "n_edges": int(values.size),
                "mean_px": float(values.mean()),
                "median_px": float(np.median(values)),
                "p95_px": float(np.percentile(values, 95)),
                "best_dx": best_dx,
                "best_dy": best_dy,
                "best_mean_px": best_mean,
                "mean_m": float(values.mean() * resolution),
                "best_mean_m": float(best_mean * resolution),
                "status": "PASS" if values.mean() <= 3 else "FAIL",
            }
        )
        rows.append(base)

result = pd.DataFrame(rows)
result.to_csv(OUTPUT / "alignment_results.csv", index=False)

valid = result[result["status"].isin(["PASS", "FAIL"])]

summary = {
    "total_sampled": len(result),
    "valid_patches": len(valid),
    "mean_patch_distance_px": valid["mean_px"].mean() if not valid.empty else np.nan,
    "median_patch_distance_px": valid["mean_px"].median() if not valid.empty else np.nan,
    "p95_patch_distance_px": valid["mean_px"].quantile(0.95) if not valid.empty else np.nan,
    "mean_after_best_shift_px": valid["best_mean_px"].mean() if not valid.empty else np.nan,
    "resolution_m_per_px": resolution,
}

pd.DataFrame([summary]).to_csv(OUTPUT / "alignment_summary.csv", index=False)
print(pd.DataFrame([summary]).to_string(index=False))