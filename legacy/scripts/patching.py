from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterio.windows import bounds as window_bounds
from shapely.geometry import box, Polygon

import h3


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data")
ORTHO_PATH = DATA_DIR / "campus.tif"

PROCESSED_DIR = DATA_DIR / "processed"

BUILDINGS_PATH = PROCESSED_DIR / "buildings.geojson"
VEGETATION_PATH = PROCESSED_DIR / "vegetation.geojson"
ROADS_PATH = PROCESSED_DIR / "roads.geojson"
WATER_PATH = PROCESSED_DIR / "water.geojson"

PATCHES_DIR = DATA_DIR / "patches"
IMAGES_DIR = PATCHES_DIR / "images"
MASKS_DIR = PATCHES_DIR / "masks"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
MASKS_DIR.mkdir(parents=True, exist_ok=True)


# Dataset parameters
PATCH_SIZE = 640
H3_RES = 9
TRAIN_RATIO = 0.8
SEED = 42


# ============================================================
# CLASS DEFINITIONS
# ============================================================

BACKGROUND = 0
BUILDING = 1
VEGETATION = 2
ROAD = 3
WATER = 4

CLASS_NAMES = {
    BACKGROUND: "background",
    BUILDING: "building",
    VEGETATION: "vegetation",
    ROAD: "road",
    WATER: "water",
}


# Explicit overlap priority.
#
# Higher number = higher priority in the final mask.
#
# water > building > road > vegetation > background

CLASS_PRIORITY = {
    BACKGROUND: 0,
    VEGETATION: 1,
    ROAD: 2,
    BUILDING: 3,
    WATER: 4,
}


# ============================================================
# START
# ============================================================

print("\n" + "=" * 80)
print("OSM ORTHOPHOTO SEGMENTATION - H3 PATCHING")
print("=" * 80)

print("\nConfiguration:")
print(f"  Orthophoto:       {ORTHO_PATH}")
print(f"  Patch size:       {PATCH_SIZE} x {PATCH_SIZE} px")
print(f"  H3 resolution:    {H3_RES}")
print(f"  Train ratio:      {TRAIN_RATIO}")
print(f"  Random seed:      {SEED}")

print("\nClass definitions:")
for class_id, class_name in CLASS_NAMES.items():
    print(
        f"  {class_id}: {class_name}"
    )

print("\nOverlap priority:")
print(
    "  water > building > road > vegetation > background"
)


# ============================================================
# LOAD PROCESSED OSM LAYERS
# ============================================================

print("\n" + "=" * 80)
print("1. LOADING PROCESSED OSM LAYERS")
print("=" * 80)

buildings = gpd.read_file(BUILDINGS_PATH)
vegetation = gpd.read_file(VEGETATION_PATH)
roads = gpd.read_file(ROADS_PATH)
water = gpd.read_file(WATER_PATH)

print(f"Buildings:   {len(buildings):,}")
print(f"Vegetation:  {len(vegetation):,}")
print(f"Roads:       {len(roads):,}")
print(f"Water:       {len(water):,}")


# ============================================================
# LOAD ORTHOPHOTO INFORMATION
# ============================================================

print("\n" + "=" * 80)
print("2. LOADING ORTHOPHOTO")
print("=" * 80)

with rasterio.open(ORTHO_PATH) as src:

    raster_crs = src.crs
    raster_bounds = src.bounds
    raster_width = src.width
    raster_height = src.height
    raster_res = src.res
    raster_count = src.count

print(f"CRS:          {raster_crs}")
print(f"Size:         {raster_width} x {raster_height} px")
print(f"Resolution:   {raster_res}")
print(f"Bands:        {raster_count}")
print(f"Bounds:       {raster_bounds}")


# ============================================================
# REPROJECT OSM LAYERS
# ============================================================

print("\n" + "=" * 80)
print("3. CRS CONSISTENCY")
print("=" * 80)

for name, gdf in [
    ("buildings", buildings),
    ("vegetation", vegetation),
    ("roads", roads),
    ("water", water),
]:

    if gdf.crs != raster_crs:

        print(
            f"  Reprojecting {name}: "
            f"{gdf.crs} -> {raster_crs}"
        )

        gdf.to_crs(
            raster_crs,
            inplace=True,
        )

    else:

        print(
            f"  {name}: already in orthophoto CRS"
        )

print("\nAll OSM layers are in the orthophoto CRS.")


# ============================================================
# ORTHOPHOTO BOUNDING BOX
# ============================================================

ortho_bbox = box(
    raster_bounds.left,
    raster_bounds.bottom,
    raster_bounds.right,
    raster_bounds.top,
)

ortho_bbox_gdf = gpd.GeoDataFrame(
    geometry=[ortho_bbox],
    crs=raster_crs,
)


# ============================================================
# GENERATE H3 HEXAGONS
# ============================================================

print("\n" + "=" * 80)
print("4. H3 SPATIAL GRID")
print("=" * 80)

print(
    "Converting orthophoto bounding box "
    "to EPSG:4326 for H3..."
)

ortho_bbox_4326 = (
    ortho_bbox_gdf
    .to_crs("EPSG:4326")
    .geometry.iloc[0]
)


# GeoJSON uses (longitude, latitude).
bbox_geojson = {
    "type": "Polygon",
    "coordinates": [
        list(
            ortho_bbox_4326.exterior.coords
        )
    ],
}


print(
    f"Generating H3 cells at resolution {H3_RES}..."
)

hexagons = h3.geo_to_cells(
    bbox_geojson,
    H3_RES,
)


def h3_cell_to_polygon(cell_id):
    """
    Convert H3 cell boundary to a Shapely polygon.

    H3 returns:
        (latitude, longitude)

    Shapely expects:
        (x, y) = (longitude, latitude)
    """

    boundary = h3.cell_to_boundary(
        cell_id
    )

    return Polygon(
        [
            (lon, lat)
            for lat, lon in boundary
        ]
    )


hex_gdf = gpd.GeoDataFrame(
    {
        "hex_id": list(hexagons),

        "geometry": [
            h3_cell_to_polygon(h)
            for h in hexagons
        ],
    },
    crs="EPSG:4326",
)

print(
    f"Generated {len(hex_gdf)} H3 hexagons "
    f"at resolution {H3_RES}."
)


# ============================================================
# PROJECT H3 TO ORTHOPHOTO CRS
# ============================================================

hex_gdf = hex_gdf.to_crs(
    raster_crs
)

print(
    f"Hex CRS: {hex_gdf.crs}"
)

if len(hex_gdf) > 0:

    print(
        "First hex bounds: "
        f"{hex_gdf.iloc[0].geometry.bounds}"
    )

print(
    f"Orthophoto bounds: "
    f"{ortho_bbox.bounds}"
)


# ============================================================
# SPATIAL FILTERING
# ============================================================

hex_intersect = hex_gdf[
    hex_gdf.intersects(
        ortho_bbox
    )
].copy()

print(
    f"H3 cells intersecting orthophoto: "
    f"{len(hex_intersect)}"
)

hex_gdf = (
    hex_intersect
    .reset_index(drop=True)
)

if len(hex_gdf) == 0:

    raise RuntimeError(
        "No H3 hexagons intersect the orthophoto. "
        "Check CRS and H3 coordinate conversion."
    )

print(
    f"Using {len(hex_gdf)} H3 hexagons "
    "after spatial filtering."
)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

print("\n" + "=" * 80)
print("5. H3 TRAIN / VALIDATION SPLIT")
print("=" * 80)

hex_gdf = (
    hex_gdf
    .sample(
        frac=1,
        random_state=SEED,
    )
    .reset_index(drop=True)
)

n_train_hex = int(
    len(hex_gdf) * TRAIN_RATIO
)

hex_gdf["split"] = "val"

if n_train_hex > 0:

    hex_gdf.loc[
        : n_train_hex - 1,
        "split"
    ] = "train"

train_hex_count = int(
    (hex_gdf["split"] == "train").sum()
)

val_hex_count = int(
    (hex_gdf["split"] == "val").sum()
)

print(
    f"Total H3 hexagons:     {len(hex_gdf)}"
)

print(
    f"Train H3 hexagons:     {train_hex_count}"
)

print(
    f"Validation H3 hexagons: {val_hex_count}"
)

print(
    f"Train ratio:            {TRAIN_RATIO:.2f}"
)

print(
    f"Random seed:            {SEED}"
)


# ============================================================
# MASK RASTERIZATION
# ============================================================

def rasterize_multiclass_mask(buildings_gdf, vegetation_gdf, roads_gdf, water_gdf, transform, shape):
    mask = np.zeros(shape, dtype=np.uint8)
    layers = {
        VEGETATION: vegetation_gdf,
        ROAD: roads_gdf,
        BUILDING: buildings_gdf,
        WATER: water_gdf,
    }
    # Sortiraj po CLASS_PRIORITY da redosled bude EKSPLICITNO
    # vođen istom promenljivom koja se i ispisuje, ne hardkodiran.
    for class_id in sorted(layers, key=lambda c: CLASS_PRIORITY[c]):
        gdf = layers[class_id]
        if gdf.empty:
            continue
        shapes = [(geom, class_id) for geom in gdf.geometry if geom is not None and not geom.is_empty]
        if not shapes:
            continue
        rasterized = rasterize(shapes, out_shape=shape, transform=transform, fill=0, all_touched=True, dtype=np.uint8)
        mask[rasterized > 0] = class_id
    return mask

    # --------------------------------------------------------
    # Vegetation
    # --------------------------------------------------------

    if not vegetation_gdf.empty:

        shapes = [
            (geom, VEGETATION)
            for geom in vegetation_gdf.geometry
            if geom is not None
            and not geom.is_empty
        ]

        if shapes:

            rasterized = rasterize(
                shapes,
                out_shape=shape,
                transform=transform,
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            )

            mask[
                rasterized > 0
            ] = VEGETATION


    # --------------------------------------------------------
    # Roads
    # --------------------------------------------------------

    if not roads_gdf.empty:

        shapes = [
            (geom, ROAD)
            for geom in roads_gdf.geometry
            if geom is not None
            and not geom.is_empty
        ]

        if shapes:

            rasterized = rasterize(
                shapes,
                out_shape=shape,
                transform=transform,
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            )

            mask[
                rasterized > 0
            ] = ROAD


    # --------------------------------------------------------
    # Buildings
    # --------------------------------------------------------

    if not buildings_gdf.empty:

        shapes = [
            (geom, BUILDING)
            for geom in buildings_gdf.geometry
            if geom is not None
            and not geom.is_empty
        ]

        if shapes:

            rasterized = rasterize(
                shapes,
                out_shape=shape,
                transform=transform,
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            )

            mask[
                rasterized > 0
            ] = BUILDING


    # --------------------------------------------------------
    # Water
    # --------------------------------------------------------

    if not water_gdf.empty:

        shapes = [
            (geom, WATER)
            for geom in water_gdf.geometry
            if geom is not None
            and not geom.is_empty
        ]

        if shapes:

            rasterized = rasterize(
                shapes,
                out_shape=shape,
                transform=transform,
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            )

            mask[
                rasterized > 0
            ] = WATER


    return mask


# ============================================================
# PATCH GENERATION FUNCTION
# ============================================================

def get_patches_in_hex(
    hex_geom,
    src,
    patch_size=PATCH_SIZE,
):
    """
    Generate candidate 640 x 640 pixel windows
    whose spatial footprint intersects the H3 hexagon.

    Returns:
        list of (row, col)
    """

    patches = []

    minx, miny, maxx, maxy = (
        hex_geom.bounds
    )


    # --------------------------------------------------------
    # Convert spatial bounds to pixel coordinates
    # --------------------------------------------------------

    col_start = max(
        0,
        int(
            (
                minx
                - src.bounds.left
            )
            / src.res[0]
        ),
    )

    row_start = max(
        0,
        int(
            (
                src.bounds.top
                - maxy
            )
            / src.res[1]
        ),
    )

    col_end = min(
        src.width,
        int(
            (
                maxx
                - src.bounds.left
            )
            / src.res[0]
        ),
    )

    row_end = min(
        src.height,
        int(
            (
                src.bounds.top
                - miny
            )
            / src.res[1]
        ),
    )


    # --------------------------------------------------------
    # Generate fixed non-overlapping raster windows
    # --------------------------------------------------------

    for row in range(
        row_start,
        row_end - patch_size + 1,
        patch_size,
    ):

        for col in range(
            col_start,
            col_end - patch_size + 1,
            patch_size,
        ):

            window = Window(
                col,
                row,
                patch_size,
                patch_size,
            )

            patch_bounds = window_bounds(
                window,
                src.transform,
            )

            patch_geom = box(
                *patch_bounds
            )

            if hex_geom.intersects(
                patch_geom
            ):

                patches.append(
                    (row, col)
                )

    return patches


# ============================================================
# DATASET GENERATION
# ============================================================

print("\n" + "=" * 80)
print("6. GENERATING UNIQUE 640 x 640 PATCHES")
print("=" * 80)

print(
    "Gaussian label smoothing: DISABLED"
)

print(
    "Patch uniqueness key: "
    "(row, col)"
)

print(
    "H3 split: "
    "performed before patch generation"
)


patch_data = []
h3_statistics = []

patch_id = 0


# Every physical raster window is identified
# by its row/column position.
#
# This prevents duplicate patches when one raster
# window intersects multiple neighboring H3 cells.

seen_windows = set()


total_candidate_windows = 0
duplicate_windows = 0


# ============================================================
# LOOP THROUGH H3 CELLS
# ============================================================

with rasterio.open(
    ORTHO_PATH
) as src:

    for idx, hex_row in hex_gdf.iterrows():

        hex_geom = hex_row.geometry
        hex_id = hex_row.hex_id
        split = hex_row.split


        candidate_patches = (
            get_patches_in_hex(
                hex_geom,
                src,
                patch_size=PATCH_SIZE,
            )
        )

        candidate_count = len(
            candidate_patches
        )

        unique_count = 0


        # Pixel statistics for this H3 cell
        h3_class_pixels = {
            class_id: 0
            for class_id in CLASS_NAMES
        }


        for row, col in candidate_patches:

            total_candidate_windows += 1


            # ------------------------------------------------
            # UNIQUE WINDOW CHECK
            # ------------------------------------------------

            window_key = (
                int(row),
                int(col),
            )

            if window_key in seen_windows:

                duplicate_windows += 1

                continue

            seen_windows.add(
                window_key
            )

            unique_count += 1


            # ------------------------------------------------
            # CREATE RASTER WINDOW
            # ------------------------------------------------

            window = Window(
                col,
                row,
                PATCH_SIZE,
                PATCH_SIZE,
            )

            transform = (
                src.window_transform(
                    window
                )
            )

            patch_bounds = (
                window_bounds(
                    window,
                    src.transform,
                )
            )

            patch_geom = box(
                *patch_bounds
            )


            # ------------------------------------------------
            # SELECT OSM OBJECTS
            # ------------------------------------------------

            b_patch = buildings[
                buildings.intersects(
                    patch_geom
                )
            ]

            v_patch = vegetation[
                vegetation.intersects(
                    patch_geom
                )
            ]

            r_patch = roads[
                roads.intersects(
                    patch_geom
                )
            ]

            w_patch = water[
                water.intersects(
                    patch_geom
                )
            ]


            # ------------------------------------------------
            # READ RGB
            # ------------------------------------------------

            rgb = src.read(
                [1, 2, 3],
                window=window,
            )

            rgb = np.moveaxis(
                rgb,
                0,
                -1,
            )


            # ------------------------------------------------
            # CREATE MULTICLASS MASK
            # ------------------------------------------------

            mask = (
                rasterize_multiclass_mask(
                    b_patch,
                    v_patch,
                    r_patch,
                    w_patch,
                    transform,
                    (
                        PATCH_SIZE,
                        PATCH_SIZE,
                    ),
                )
            )


            # ------------------------------------------------
            # CLASS PIXEL COUNTS
            # ------------------------------------------------

            class_pixel_counts = (
                np.bincount(
                    mask.ravel(),
                    minlength=5,
                )
            )

            for class_id in CLASS_NAMES:

                h3_class_pixels[
                    class_id
                ] += int(
                    class_pixel_counts[
                        class_id
                    ]
                )


            # ------------------------------------------------
            # SAVE RGB PATCH
            # ------------------------------------------------

            rgb_file = (
                f"patch_{patch_id:05d}.npy"
            )

            np.save(
                IMAGES_DIR / rgb_file,
                rgb,
            )


            # ------------------------------------------------
            # SAVE HARD MASK
            # ------------------------------------------------

            mask_file = (
                f"patch_{patch_id:05d}.npy"
            )

            np.save(
                MASKS_DIR / mask_file,
                mask,
            )


            # ------------------------------------------------
            # PATCH METADATA
            # ------------------------------------------------

            patch_data.append(
                {
                    "patch_id":
                        f"{patch_id:05d}",

                    "hex_id":
                        hex_id,

                    "split":
                        split,

                    "row":
                        int(row),

                    "col":
                        int(col),

                    "rgb_file":
                        f"images/{rgb_file}",

                    "mask_file":
                        f"masks/{mask_file}",

                    "background_pixels":
                        int(
                            class_pixel_counts[0]
                        ),

                    "building_pixels":
                        int(
                            class_pixel_counts[1]
                        ),

                    "vegetation_pixels":
                        int(
                            class_pixel_counts[2]
                        ),

                    "road_pixels":
                        int(
                            class_pixel_counts[3]
                        ),

                    "water_pixels":
                        int(
                            class_pixel_counts[4]
                        ),
                }
            )

            patch_id += 1


        # ----------------------------------------------------
        # H3 CELL STATISTICS
        # ----------------------------------------------------

        h3_statistics.append(
            {
                "hex_id":
                    hex_id,

                "split":
                    split,

                "candidate_patches":
                    candidate_count,

                "unique_patches":
                    unique_count,

                "background_pixels":
                    h3_class_pixels[0],

                "building_pixels":
                    h3_class_pixels[1],

                "vegetation_pixels":
                    h3_class_pixels[2],

                "road_pixels":
                    h3_class_pixels[3],

                "water_pixels":
                    h3_class_pixels[4],
            }
        )


# ============================================================
# DATAFRAMES
# ============================================================

df = pd.DataFrame(
    patch_data
)

h3_df = pd.DataFrame(
    h3_statistics
)


# ============================================================
# SAVE DATASET CSV
# ============================================================

dataset_csv = (
    PATCHES_DIR
    / "dataset.csv"
)

df.to_csv(
    dataset_csv,
    index=False,
)


# ============================================================
# SAVE H3 STATISTICS
# ============================================================

h3_csv = (
    PATCHES_DIR
    / "h3_statistics.csv"
)

h3_df.to_csv(
    h3_csv,
    index=False,
)


# ============================================================
# SAVE PATCH STATISTICS
# ============================================================

patch_statistics_csv = (
    PATCHES_DIR
    / "patch_statistics.csv"
)

patch_stats = df[
    [
        "patch_id",
        "hex_id",
        "split",
        "row",
        "col",
        "background_pixels",
        "building_pixels",
        "vegetation_pixels",
        "road_pixels",
        "water_pixels",
    ]
].copy()

patch_stats.to_csv(
    patch_statistics_csv,
    index=False,
)


# ============================================================
# DATASET SUMMARY
# ============================================================

train_patch_count = int(
    (df["split"] == "train").sum()
)

val_patch_count = int(
    (df["split"] == "val").sum()
)


dataset_summary = {
    "patch_size_px":
        PATCH_SIZE,

    "h3_resolution":
        H3_RES,

    "random_seed":
        SEED,

    "train_ratio":
        TRAIN_RATIO,

    "total_h3_hexagons":
        len(hex_gdf),

    "train_h3_hexagons":
        train_hex_count,

    "val_h3_hexagons":
        val_hex_count,

    "candidate_patch_windows":
        total_candidate_windows,

    "duplicate_windows_removed":
        duplicate_windows,

    "unique_patches":
        patch_id,

    "train_patches":
        train_patch_count,

    "val_patches":
        val_patch_count,

    "patch_uniqueness_verified":
        patch_id == len(seen_windows),
}


summary_csv = (
    PATCHES_DIR
    / "dataset_summary.csv"
)

summary_df = pd.DataFrame(
    [dataset_summary]
)

summary_df.to_csv(
    summary_csv,
    index=False,
)


# ============================================================
# FINAL DATASET STATISTICS
# ============================================================

print("\n" + "=" * 80)
print("7. FINAL DATASET STATISTICS")
print("=" * 80)

print(
    f"Candidate patch windows: "
    f"{total_candidate_windows:,}"
)

print(
    f"Duplicate windows removed: "
    f"{duplicate_windows:,}"
)

print(
    f"Unique patches generated: "
    f"{patch_id:,}"
)

print(
    f"Unique (row, col) windows: "
    f"{len(seen_windows):,}"
)


# ============================================================
# UNIQUENESS CHECK
# ============================================================

print("\nPatch uniqueness check:")

if patch_id != len(seen_windows):

    raise RuntimeError(
        "FAILED: generated patch count does not "
        "match number of unique raster windows."
    )

if df["patch_id"].duplicated().any():

    raise RuntimeError(
        "FAILED: duplicate patch_id values detected."
    )

if df[
    ["row", "col"]
].duplicated().any():

    raise RuntimeError(
        "FAILED: duplicate (row, col) windows detected."
    )

print(
    "  [PASSED] Every generated patch "
    "has a unique raster window."
)


# ============================================================
# PATCH COUNTS BY SPLIT
# ============================================================

print("\n" + "=" * 80)
print("PATCH DISTRIBUTION BY SPLIT")
print("=" * 80)

print(
    f"Train patches: "
    f"{train_patch_count:,}"
)

print(
    f"Validation patches: "
    f"{val_patch_count:,}"
)

if patch_id > 0:

    print(
        f"Train patch ratio: "
        f"{train_patch_count / patch_id:.2%}"
    )

    print(
        f"Validation patch ratio: "
        f"{val_patch_count / patch_id:.2%}"
    )


# ============================================================
# H3 PATCH DISTRIBUTION
# ============================================================

print("\n" + "=" * 80)
print("H3 PATCH DISTRIBUTION")
print("=" * 80)

if not h3_df.empty:

    h3_distribution = (
        h3_df
        .groupby("split")["unique_patches"]
        .agg(
            [
                "count",
                "sum",
                "min",
                "max",
                "mean",
                "median",
            ]
        )
    )

    print(
        h3_distribution.to_string()
    )


# ============================================================
# CLASS BALANCE
# ============================================================

print("\n" + "=" * 80)
print("CLASS BALANCE - ENTIRE DATASET")
print("=" * 80)

if not df.empty:

    total_pixels = (
        len(df)
        * PATCH_SIZE
        * PATCH_SIZE
    )

    class_columns = {
        BACKGROUND:
            "background_pixels",

        BUILDING:
            "building_pixels",

        VEGETATION:
            "vegetation_pixels",

        ROAD:
            "road_pixels",

        WATER:
            "water_pixels",
    }


    for class_id, column in (
        class_columns.items()
    ):

        pixels = int(
            df[column].sum()
        )

        percentage = (
            pixels
            / total_pixels
            * 100
        )

        print(
            f"{CLASS_NAMES[class_id]:12s}: "
            f"{pixels:>12,} px "
            f"({percentage:6.2f}%)"
        )


# ============================================================
# CLASS BALANCE BY SPLIT
# ============================================================

print("\n" + "=" * 80)
print("CLASS BALANCE BY SPLIT")
print("=" * 80)

class_columns = {
    BACKGROUND:
        "background_pixels",

    BUILDING:
        "building_pixels",

    VEGETATION:
        "vegetation_pixels",

    ROAD:
        "road_pixels",

    WATER:
        "water_pixels",
}


for split_name in [
    "train",
    "val",
]:

    split_df = df[
        df["split"] == split_name
    ]

    if split_df.empty:
        continue

    split_total_pixels = (
        len(split_df)
        * PATCH_SIZE
        * PATCH_SIZE
    )

    print(
        f"\n{split_name.upper()} "
        f"({len(split_df):,} patches)"
    )

    for class_id, column in (
        class_columns.items()
    ):

        pixels = int(
            split_df[column].sum()
        )

        percentage = (
            pixels
            / split_total_pixels
            * 100
        )

        print(
            f"  {CLASS_NAMES[class_id]:12s}: "
            f"{pixels:>12,} px "
            f"({percentage:6.2f}%)"
        )


# ============================================================
# H3-LEVEL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("H3-LEVEL SUMMARY")
print("=" * 80)

if not h3_df.empty:

    print(
        f"Total H3 cells: "
        f"{len(h3_df):,}"
    )

    print(
        f"Train H3 cells: "
        f"{train_hex_count:,}"
    )

    print(
        f"Validation H3 cells: "
        f"{val_hex_count:,}"
    )

    print(
        f"Total candidate patches: "
        f"{total_candidate_windows:,}"
    )

    print(
        f"Duplicate candidates: "
        f"{duplicate_windows:,}"
    )

    print(
        f"Final unique patches: "
        f"{patch_id:,}"
    )


# ============================================================
# OUTPUT FILE VERIFICATION
# ============================================================

print("\n" + "=" * 80)
print("8. OUTPUT FILE VERIFICATION")
print("=" * 80)

output_files = [
    dataset_csv,
    h3_csv,
    patch_statistics_csv,
    summary_csv,
]


for path in output_files:

    if not path.exists():

        raise RuntimeError(
            f"Expected output file was not created: "
            f"{path}"
        )

    size_kb = (
        path.stat().st_size
        / 1024
    )

    print(
        f"[OK] {path} "
        f"({size_kb:.1f} KB)"
    )


# ============================================================
# OUTPUT SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("9. DATASET OUTPUT")
print("=" * 80)

print(
    f"RGB patches:       {IMAGES_DIR}"
)

print(
    f"Hard masks:        {MASKS_DIR}"
)

print(
    f"Dataset index:     {dataset_csv}"
)

print(
    f"H3 statistics:     {h3_csv}"
)

print(
    f"Patch statistics:  {patch_statistics_csv}"
)

print(
    f"Dataset summary:   {summary_csv}"
)


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 80)
print("PATCHING COMPLETE")
print("=" * 80)

print(
    f"H3 cells:           {len(hex_gdf)}"
)

print(
    f"Train / Val H3:     "
    f"{train_hex_count} / {val_hex_count}"
)

print(
    f"Unique patches:     {patch_id:,}"
)

print(
    f"Duplicate windows:  {duplicate_windows:,}"
)

print(
    "Gaussian smoothing: NOT APPLIED"
)

print(
    "Patch uniqueness:   VERIFIED"
)

print(
    "Output statistics:  SAVED"
)

print("=" * 80)