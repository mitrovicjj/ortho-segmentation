from pathlib import Path
import json

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from rasterio.features import rasterize
from rasterio.windows import Window, bounds as window_bounds
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box


# ============================================================
# Configuration
# ============================================================

ORTHO = Path(r"data\campus.tif")
BUILDINGS = Path(r"data\processed\buildings.geojson")
OUTPUT = Path(r"data\alignment_output")

N_PATCHES = 50
PATCH_SIZE = 640
SEED = 42

CANNY_LOW = 50
CANNY_HIGH = 150
GAUSSIAN_KERNEL = (5, 5)

EVALUATION_BUFFER_PX = 20
SEARCH_RADIUS_PX = 30

DISTANCE_THRESHOLD_PX = 3.0
MIN_SHIFT_IMPROVEMENT_PX = 0.5

# A global shift is accepted only if at least this fraction
# of valid patches supports a meaningful shift.
MIN_SHIFT_SUPPORT = 0.60

SAVE_QGIS_FILES = True
SAVE_PREVIEW_IMAGES = True


# ============================================================
# Output directories
# ============================================================

OUTPUT.mkdir(parents=True, exist_ok=True)

OVERLAY_DIR = OUTPUT / "overlays"
QGIS_DIR = OUTPUT / "qgis_layers"

if SAVE_PREVIEW_IMAGES:
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

if SAVE_QGIS_FILES:
    QGIS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Utility functions
# ============================================================

def to_uint8(array):
    """Robust conversion of raster data to uint8."""
    array = np.nan_to_num(array).astype(np.float32)

    low, high = np.percentile(array, [2, 98])

    if high <= low:
        return np.zeros(array.shape, dtype=np.uint8)

    result = (array - low) * 255.0 / (high - low)
    return np.clip(result, 0, 255).astype(np.uint8)


def shift_mask(mask, dx, dy):
    """
    Shift a binary mask by integer pixels.

    Positive dx moves right.
    Positive dy moves down.
    """
    output = np.zeros_like(mask, dtype=bool)

    height, width = mask.shape

    src_x0 = max(0, -dx)
    src_x1 = min(width, width - dx) if dx >= 0 else width

    src_y0 = max(0, -dy)
    src_y1 = min(height, height - dy) if dy >= 0 else height

    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)

    copy_width = max(0, src_x1 - src_x0)
    copy_height = max(0, src_y1 - src_y0)

    dst_x1 = dst_x0 + copy_width
    dst_y1 = dst_y0 + copy_height

    if dst_x1 > dst_x0 and dst_y1 > dst_y0:
        output[dst_y0:dst_y1, dst_x0:dst_x1] = (
            mask[src_y0:src_y1, src_x0:src_x1]
        )

    return output


def write_single_band_geotiff(
    path,
    array,
    transform,
    crs,
):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(array.astype(np.uint8), 1)


def write_rgb_geotiff(
    path,
    rgb,
    transform,
    crs,
):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=rgb.shape[0],
        width=rgb.shape[1],
        count=3,
        dtype="uint8",
        crs=crs,
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(np.moveaxis(rgb, -1, 0))


def save_overlay(
    path,
    rgb,
    boundary,
    canny,
    shifted_boundary=None,
):
    """
    Overlay colors:
    red   = original OSM boundary
    blue  = Canny edges
    green = shifted OSM boundary
    """
    image = rgb.copy()

    if boundary.any():
        image[boundary] = (
            0.45 * image[boundary]
            + 0.55 * np.array([255, 0, 0])
        ).astype(np.uint8)

    if canny.any():
        image[canny] = (
            0.45 * image[canny]
            + 0.55 * np.array([0, 120, 255])
        ).astype(np.uint8)

    if shifted_boundary is not None and shifted_boundary.any():
        image[shifted_boundary] = (
            0.35 * image[shifted_boundary]
            + 0.65 * np.array([0, 255, 0])
        ).astype(np.uint8)

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image_bgr)


def detect_canny_edges(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL, 0)

    return cv2.Canny(
        gray,
        threshold1=CANNY_LOW,
        threshold2=CANNY_HIGH,
    ) > 0


def rasterize_boundaries(
    geometries,
    transform,
    shape,
):
    shapes = [
        (geometry.boundary, 1)
        for geometry in geometries
        if geometry is not None
        and not geometry.is_empty
    ]

    if not shapes:
        return np.zeros(shape, dtype=bool)

    mask = rasterize(
        shapes,
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    )

    return mask.astype(bool)


def select_random_patches_with_buildings(
    src,
    buildings,
):
    """
    Select 50 random unique windows containing at least one building.
    """
    rng = np.random.default_rng(SEED)

    max_row = src.height - PATCH_SIZE
    max_col = src.width - PATCH_SIZE

    if max_row < 0 or max_col < 0:
        raise ValueError(
            "Ortofoto je manji od 640x640 piksela."
        )

    positions = set()
    max_attempts = max(N_PATCHES * 100, 5000)

    for _ in range(max_attempts):
        if len(positions) >= N_PATCHES:
            break

        row = int(rng.integers(0, max_row + 1))
        col = int(rng.integers(0, max_col + 1))

        window = Window(
            col,
            row,
            PATCH_SIZE,
            PATCH_SIZE,
        )

        bounds = box(
            *window_bounds(window, src.transform)
        )

        if buildings.intersects(bounds).any():
            positions.add((row, col))

    if len(positions) < N_PATCHES:
        raise RuntimeError(
            f"Nije moguće pronaći {N_PATCHES} patch-eva "
            f"sa zgradama. Pronađeno: {len(positions)}."
        )

    return list(enumerate(sorted(positions)))


def calculate_metrics(
    canny,
    boundary,
):
    """
    Calculate distances in both directions:

    1. detected Canny edge -> nearest OSM boundary
    2. OSM boundary -> nearest detected Canny edge

    The primary professor metric is edge_to_boundary.
    """
    if not boundary.any() or not canny.any():
        return None

    distance_to_boundary = distance_transform_edt(~boundary)
    distance_to_canny = distance_transform_edt(~canny)

    local_region = (
        distance_to_boundary
        <= EVALUATION_BUFFER_PX
    )

    local_edges = canny & local_region
    local_boundary = boundary & (
        distance_to_canny <= EVALUATION_BUFFER_PX
    )

    edge_values = distance_to_boundary[local_edges]
    boundary_values = distance_to_canny[local_boundary]

    if edge_values.size == 0 or boundary_values.size == 0:
        return None

    return {
        "edge_to_boundary_values": edge_values,
        "boundary_to_edge_values": boundary_values,
        "edge_to_boundary_mean_px": float(
            edge_values.mean()
        ),
        "edge_to_boundary_median_px": float(
            np.median(edge_values)
        ),
        "edge_to_boundary_p95_px": float(
            np.percentile(edge_values, 95)
        ),
        "boundary_to_edge_mean_px": float(
            boundary_values.mean()
        ),
        "symmetric_mean_px": float(
            0.5
            * (
                edge_values.mean()
                + boundary_values.mean()
            )
        ),
        "n_edges": int(edge_values.size),
        "n_boundary_pixels": int(boundary_values.size),
    }


def find_best_shift(
    canny,
    boundary,
    baseline_score,
):
    """
    Find best integer shift.

    A fixed edge region is used for every shift, so the algorithm
    cannot improve the score by simply discarding difficult edges.
    """
    if not boundary.any() or not canny.any():
        return 0, 0, baseline_score

    original_boundary_distance = (
        distance_transform_edt(~boundary)
    )

    fixed_edge_region = canny & (
        original_boundary_distance
        <= SEARCH_RADIUS_PX + EVALUATION_BUFFER_PX
    )

    if not fixed_edge_region.any():
        return 0, 0, baseline_score

    distance_to_canny = distance_transform_edt(~canny)

    best_dx = 0
    best_dy = 0
    best_score = baseline_score

    for dy in range(
        -SEARCH_RADIUS_PX,
        SEARCH_RADIUS_PX + 1,
    ):
        for dx in range(
            -SEARCH_RADIUS_PX,
            SEARCH_RADIUS_PX + 1,
        ):
            shifted_boundary = shift_mask(
                boundary,
                dx,
                dy,
            )

            if not shifted_boundary.any():
                continue

            shifted_boundary_distance = (
                distance_transform_edt(
                    ~shifted_boundary
                )
            )

            edge_distances = (
                shifted_boundary_distance[
                    fixed_edge_region
                ]
            )

            local_shifted_boundary = (
                shifted_boundary
                & (
                    distance_to_canny
                    <= SEARCH_RADIUS_PX
                    + EVALUATION_BUFFER_PX
                )
            )

            if (
                edge_distances.size == 0
                or not local_shifted_boundary.any()
            ):
                continue

            boundary_distances = (
                distance_to_canny[
                    local_shifted_boundary
                ]
            )

            symmetric_score = 0.5 * (
                edge_distances.mean()
                + boundary_distances.mean()
            )

            if symmetric_score < best_score:
                best_score = float(symmetric_score)
                best_dx = dx
                best_dy = dy

    return best_dx, best_dy, best_score


def create_empty_result(
    patch_id,
    row,
    col,
    n_buildings,
    status,
):
    return {
        "patch": patch_id,
        "row": row,
        "col": col,
        "n_buildings": n_buildings,
        "n_edges": 0,
        "n_boundary_pixels": 0,
        "mean_px": np.nan,
        "median_px": np.nan,
        "p95_px": np.nan,
        "boundary_to_edge_mean_px": np.nan,
        "symmetric_mean_px": np.nan,
        "best_dx": np.nan,
        "best_dy": np.nan,
        "best_mean_px": np.nan,
        "mean_m": np.nan,
        "best_mean_m": np.nan,
        "shift_improvement_px": np.nan,
        "shift_at_search_limit": False,
        "original_status": status,
        "corrected_status": status,
        "meaningful_shift": False,
    }


# ============================================================
# Validate input files
# ============================================================

if not ORTHO.exists():
    raise FileNotFoundError(
        f"Ortofoto ne postoji: {ORTHO}"
    )

if not BUILDINGS.exists():
    raise FileNotFoundError(
        f"Building layer ne postoji: {BUILDINGS}"
    )


# ============================================================
# Read raster metadata
# ============================================================

with rasterio.open(ORTHO) as src:
    if src.count < 3:
        raise ValueError(
            "Ortofoto mora imati najmanje 3 kanala."
        )

    raster_crs = src.crs

    if raster_crs is None:
        raise ValueError(
            "Ortofoto nema definisan CRS."
        )

    pixel_x, pixel_y = src.res

    if abs(pixel_x - pixel_y) > 1e-6:
        raise ValueError(
            "Ortofoto nema kvadratne piksele."
        )

    resolution = float(pixel_x)


# ============================================================
# Read filtered GeoJSON and align CRS
# ============================================================

buildings = gpd.read_file(BUILDINGS)

if buildings.empty:
    raise ValueError(
        "Building GeoJSON je prazan."
    )

if buildings.crs is None:
    raise ValueError(
        "Building GeoJSON nema definisan CRS."
    )

if buildings.crs != raster_crs:
    buildings = buildings.to_crs(raster_crs)

buildings = buildings[
    buildings.geometry.notna()
    & ~buildings.geometry.is_empty
].copy()


# ============================================================
# Select 50 building-containing patches
# ============================================================

with rasterio.open(ORTHO) as src:
    patches = select_random_patches_with_buildings(
        src=src,
        buildings=buildings,
    )


# ============================================================
# Process patches
# ============================================================

rows = []

with rasterio.open(ORTHO) as src:
    for patch_id, (row, col) in patches:
        window = Window(
            col,
            row,
            PATCH_SIZE,
            PATCH_SIZE,
        )

        transform = src.window_transform(window)

        bounds = box(
            *window_bounds(window, src.transform)
        )

        image = src.read(
            [1, 2, 3],
            window=window,
        )

        rgb = np.moveaxis(image, 0, -1)
        rgb = to_uint8(rgb)

        canny = detect_canny_edges(rgb)

        selected = buildings[
            buildings.intersects(bounds)
        ]

        n_buildings = len(selected)

        boundary = rasterize_boundaries(
            geometries=selected.geometry,
            transform=transform,
            shape=(PATCH_SIZE, PATCH_SIZE),
        )

        if not boundary.any():
            rows.append(
                create_empty_result(
                    patch_id,
                    row,
                    col,
                    n_buildings,
                    "NO_BOUNDARY_PIXELS",
                )
            )
            continue

        metrics = calculate_metrics(
            canny=canny,
            boundary=boundary,
        )

        if metrics is None:
            rows.append(
                create_empty_result(
                    patch_id,
                    row,
                    col,
                    n_buildings,
                    "NO_RELEVANT_EDGES",
                )
            )
            continue

        baseline_score = metrics[
            "symmetric_mean_px"
        ]

        best_dx, best_dy, best_score = (
            find_best_shift(
                canny=canny,
                boundary=boundary,
                baseline_score=baseline_score,
            )
        )

        edge_to_boundary_mean = metrics[
            "edge_to_boundary_mean_px"
        ]

        improvement = (
            baseline_score - best_score
        )

        meaningful_shift = (
            (best_dx != 0 or best_dy != 0)
            and improvement >= MIN_SHIFT_IMPROVEMENT_PX
        )

        at_search_limit = (
            abs(best_dx) == SEARCH_RADIUS_PX
            or abs(best_dy) == SEARCH_RADIUS_PX
        )

        original_status = (
            "PASS"
            if edge_to_boundary_mean
            <= DISTANCE_THRESHOLD_PX
            else "FAIL_REQUIRES_CORRECTION"
        )

        corrected_status = (
            "PASS_AFTER_SHIFT"
            if best_score <= DISTANCE_THRESHOLD_PX
            else "FAIL_AFTER_SHIFT"
        )

        shifted_boundary = shift_mask(
            boundary,
            int(best_dx),
            int(best_dy),
        )

        result = {
            "patch": patch_id,
            "row": row,
            "col": col,
            "n_buildings": n_buildings,
            "n_edges": metrics["n_edges"],
            "n_boundary_pixels": metrics[
                "n_boundary_pixels"
            ],
            "mean_px": edge_to_boundary_mean,
            "median_px": metrics[
                "edge_to_boundary_median_px"
            ],
            "p95_px": metrics[
                "edge_to_boundary_p95_px"
            ],
            "boundary_to_edge_mean_px": metrics[
                "boundary_to_edge_mean_px"
            ],
            "symmetric_mean_px": baseline_score,
            "best_dx": best_dx,
            "best_dy": best_dy,
            "best_mean_px": best_score,
            "mean_m": edge_to_boundary_mean
            * resolution,
            "best_mean_m": best_score
            * resolution,
            "shift_improvement_px": improvement,
            "shift_at_search_limit": at_search_limit,
            "original_status": original_status,
            "corrected_status": corrected_status,
            "meaningful_shift": meaningful_shift,
        }

        rows.append(result)

        patch_name = f"patch_{patch_id:03d}"

        if SAVE_PREVIEW_IMAGES:
            save_overlay(
                OVERLAY_DIR
                / f"{patch_name}_overlay.png",
                rgb,
                boundary,
                canny,
                shifted_boundary,
            )

        if SAVE_QGIS_FILES:
            write_rgb_geotiff(
                QGIS_DIR
                / f"{patch_name}_rgb.tif",
                rgb,
                transform,
                raster_crs,
            )

            write_single_band_geotiff(
                QGIS_DIR
                / f"{patch_name}_canny.tif",
                canny,
                transform,
                raster_crs,
            )

            write_single_band_geotiff(
                QGIS_DIR
                / f"{patch_name}_boundary.tif",
                boundary,
                transform,
                raster_crs,
            )

            write_single_band_geotiff(
                QGIS_DIR
                / f"{patch_name}_shifted_boundary.tif",
                shifted_boundary,
                transform,
                raster_crs,
            )


# ============================================================
# Save patch-level results
# ============================================================

result = pd.DataFrame(rows)

result.to_csv(
    OUTPUT / "alignment_results.csv",
    index=False,
)


# ============================================================
# Calculate summary
# ============================================================

valid = result[
    result["original_status"].isin(
        ["PASS", "FAIL_REQUIRES_CORRECTION"]
    )
].copy()

if valid.empty:
    raise RuntimeError(
        "Nema validnih patch-eva za izračunavanje summary-ja."
    )

original_pass_rate = float(
    (
        valid["mean_px"]
        <= DISTANCE_THRESHOLD_PX
    ).mean()
)

corrected_pass_rate = float(
    (
        valid["best_mean_px"]
        <= DISTANCE_THRESHOLD_PX
    ).mean()
)

supported_shifts = valid[
    valid["meaningful_shift"]
].copy()

shift_support = (
    len(supported_shifts) / len(valid)
)

global_shift_accepted = (
    shift_support >= MIN_SHIFT_SUPPORT
    and not supported_shifts.empty
)

if global_shift_accepted:
    global_dx = float(
        supported_shifts["best_dx"].median()
    )

    global_dy = float(
        supported_shifts["best_dy"].median()
    )
else:
    global_dx = np.nan
    global_dy = np.nan


summary = {
    "n_samples_requested": N_PATCHES,
    "n_samples_processed": len(result),
    "valid_patches": len(valid),
    "patch_size_px": PATCH_SIZE,
    "resolution_m_per_px": resolution,
    "canny_low": CANNY_LOW,
    "canny_high": CANNY_HIGH,
    "evaluation_buffer_px": EVALUATION_BUFFER_PX,
    "search_radius_px": SEARCH_RADIUS_PX,
    "distance_threshold_px": DISTANCE_THRESHOLD_PX,
    "mean_patch_distance_px": float(
        valid["mean_px"].mean()
    ),
    "median_patch_distance_px": float(
        valid["mean_px"].median()
    ),
    "p95_patch_distance_px": float(
        valid["mean_px"].quantile(0.95)
    ),
    "mean_after_best_shift_px": float(
        valid["best_mean_px"].mean()
    ),
    "original_pass_rate": original_pass_rate,
    "corrected_pass_rate": corrected_pass_rate,
    "meaningful_shift_patches": len(
        supported_shifts
    ),
    "shift_support": float(shift_support),
    "global_shift_accepted": bool(
        global_shift_accepted
    ),
    "global_dx_px": global_dx,
    "global_dy_px": global_dy,
    "patches_at_search_limit": int(
        valid["shift_at_search_limit"].sum()
    ),
}


with open(
    OUTPUT / "alignment_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        summary,
        file,
        indent=2,
        ensure_ascii=False,
        allow_nan=True,
    )


pd.DataFrame([summary]).to_csv(
    OUTPUT / "alignment_summary.csv",
    index=False,
)


print("\nAlignment validation summary:\n")
print(
    pd.DataFrame([summary])
    .T
    .to_string(header=False)
)