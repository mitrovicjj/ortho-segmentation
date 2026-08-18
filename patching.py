from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from scipy.ndimage import gaussian_filter
from shapely.geometry import box, Polygon
from rasterio.windows import bounds as window_bounds

import h3  # h3 4.x


# ============================
# Konfiguracija
# ============================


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
(MASKS_DIR / "sigma_2").mkdir(parents=True, exist_ok=True)


PATCH_SIZE = 640
H3_RES = 9  # H3 rezolucija (veći broj = manji hexagoni; 8–10 je obično OK za ortofoto)
TRAIN_RATIO = 0.8
SEED = 42


# ============================
# Učitavanje OSM slojeva
# ============================


buildings = gpd.read_file(BUILDINGS_PATH)
vegetation = gpd.read_file(VEGETATION_PATH)
roads = gpd.read_file(ROADS_PATH)
water = gpd.read_file(WATER_PATH)


# Proveri CRS ortofota
with rasterio.open(ORTHO_PATH) as src:
    raster_crs = src.crs
    raster_bounds = src.bounds


# Konvertuj sve u CRS ortofota
# Konvertuj sve u CRS ortofota
if buildings.crs != raster_crs:
    buildings = buildings.to_crs(raster_crs)

if vegetation.crs != raster_crs:
    vegetation = vegetation.to_crs(raster_crs)

if roads.crs != raster_crs:
    roads = roads.to_crs(raster_crs)

if water.crs != raster_crs:
    water = water.to_crs(raster_crs)


# ============================
# Generisanje H3 hexagona preko ortofota
# ============================

# Bounding box ortofota u CRS-u ortofota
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

# H3 radi u geografskim koordinatama (lat/lon)
ortho_bbox_4326 = ortho_bbox_gdf.to_crs("EPSG:4326").geometry.iloc[0]

# GeoJSON koristi (lon, lat) redoslijed
bbox_geojson = {
    "type": "Polygon",
    "coordinates": [list(ortho_bbox_4326.exterior.coords)],
}

# Generiši H3 ćelije
hexagons = h3.geo_to_cells(bbox_geojson, H3_RES)


def h3_cell_to_polygon(cell_id):
    """
    H3 vraća boundary kao (lat, lon).
    Shapely očekuje (x, y) = (lon, lat).
    """
    boundary = h3.cell_to_boundary(cell_id)

    return Polygon(
        [(lon, lat) for lat, lon in boundary]
    )


# H3 poligoni su trenutno u EPSG:4326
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

print(f"Generated {len(hex_gdf)} H3 hexagons at resolution {H3_RES}.")

# Konvertuj H3 poligone direktno u CRS ortofota
hex_gdf = hex_gdf.to_crs(raster_crs)

print(f"Hex CRS: {hex_gdf.crs}")

if len(hex_gdf) > 0:
    print(f"Hex bounds (first): {hex_gdf.iloc[0].geometry.bounds}")

print(f"Ortho bounds: {ortho_bbox.bounds}")


# Zadrži samo hexagone koji seku ortofoto
hex_intersect = hex_gdf[
    hex_gdf.intersects(ortho_bbox)
].copy()

print(
    f"Hexagons that intersect ortho bbox: "
    f"{len(hex_intersect)}"
)

hex_gdf = hex_intersect.reset_index(drop=True)

print(
    f"Using {len(hex_gdf)} H3 hexagons "
    f"after spatial filtering."
)

if len(hex_gdf) == 0:
    raise RuntimeError(
        "No H3 hexagons intersect the orthophoto. "
        "Check CRS and H3 coordinate order."
    )

# ============================
# Funkcije
# ============================


def rasterize_multiclass_mask(
    buildings_gdf,
    vegetation_gdf,
    roads_gdf,
    water_gdf,
    transform,
    shape,
):
    mask = np.zeros(shape, dtype=np.uint8)

    # Prvo vegetacija (najniži prioritet)
    if not vegetation_gdf.empty:
        shapes = [(geom, 2) for geom in vegetation_gdf.geometry if geom is not None and not geom.is_empty]
        if shapes:
            rasterized = rasterize(shapes, out_shape=shape, transform=transform, fill=0, all_touched=True, dtype=np.uint8)
            mask[rasterized > 0] = 2

    # Zatim putevi
    if not roads_gdf.empty:
        shapes = [(geom, 3) for geom in roads_gdf.geometry if geom is not None and not geom.is_empty]
        if shapes:
            rasterized = rasterize(shapes, out_shape=shape, transform=transform, fill=0, all_touched=True, dtype=np.uint8)
            mask[rasterized > 0] = 3

    # Zatim zgrade
    if not buildings_gdf.empty:
        shapes = [(geom, 1) for geom in buildings_gdf.geometry if geom is not None and not geom.is_empty]
        if shapes:
            rasterized = rasterize(shapes, out_shape=shape, transform=transform, fill=0, all_touched=True, dtype=np.uint8)
            mask[rasterized > 0] = 1

    # Na kraju voda (najviši prioritet)
    if not water_gdf.empty:
        shapes = [(geom, 4) for geom in water_gdf.geometry if geom is not None and not geom.is_empty]
        if shapes:
            rasterized = rasterize(shapes, out_shape=shape, transform=transform, fill=0, all_touched=True, dtype=np.uint8)
            mask[rasterized > 0] = 4

    return mask


def gaussian_label_smoothing(mask: np.ndarray, sigma_px: float = 2.0):
    num_classes = 5
    soft = np.zeros((num_classes, *mask.shape), dtype=np.float32)

    for class_id in range(num_classes):
        binary = (mask == class_id).astype(np.float32)
        soft[class_id] = gaussian_filter(binary, sigma=sigma_px)

    denominator = soft.sum(axis=0, keepdims=True)
    soft /= np.maximum(denominator, 1e-8)
    return soft

def get_patches_in_hex(hex_geom, src, patch_size=PATCH_SIZE):
    """
    Generiše sve 640×640 patcheve unutar bounding box-a hexagona.
    Patch mora da seče hexagon (ne mora centroid da bude unutra).
    """
    patches = []

    # Bounding box hexagona u CRS ortofota
    minx, miny, maxx, maxy = hex_geom.bounds

    # Konvertuj u piksele
    col_start = max(0, int((minx - src.bounds.left) / src.res[0]))
    row_start = max(0, int((src.bounds.top - maxy) / src.res[1]))
    col_end = min(src.width, int((maxx - src.bounds.left) / src.res[0]))
    row_end = min(src.height, int((src.bounds.top - miny) / src.res[1]))

    for row in range(row_start, row_end - patch_size + 1, patch_size):
        for col in range(col_start, col_end - patch_size + 1, patch_size):
            window = Window(col, row, patch_size, patch_size)

            # Patch bounds u CRS ortofota
            patch_bounds = window_bounds(window, src.transform)
            patch_geom = box(*patch_bounds)

            # Proveri da li patch seče hexagon
            if hex_geom.intersects(patch_geom):
                patches.append((row, col))

    return patches


# ============================
# Generisanje patch-eva po H3 hex-ovima
# ============================


rng = np.random.default_rng(SEED)


patch_data = []
patch_id = 0


# Train/val split po hex-ovima
hex_gdf = hex_gdf.sample(frac=1, random_state=SEED).reset_index(drop=True)
n_train_hex = int(len(hex_gdf) * TRAIN_RATIO)


hex_gdf.loc[: n_train_hex - 1, "split"] = "train"
hex_gdf.loc[n_train_hex:, "split"] = "val"


print(f"Train hexagons: {n_train_hex}, Val hexagons: {len(hex_gdf) - n_train_hex}")


with rasterio.open(ORTHO_PATH) as src:
    for idx, hex_row in hex_gdf.iterrows():
        hex_geom = hex_row.geometry
        hex_id = hex_row.hex_id
        split = hex_row.split

        patches = get_patches_in_hex(hex_geom, src, patch_size=PATCH_SIZE)

        for row, col in patches:
            window = Window(col, row, PATCH_SIZE, PATCH_SIZE)
            transform = src.window_transform(window)
            bounds = box(*window_bounds(window, src.transform))

            # Izaberi objekte koji seku ovaj patch
            b_patch = buildings[buildings.intersects(bounds)].copy()
            v_patch = vegetation[vegetation.intersects(bounds)].copy()
            r_patch = roads[roads.intersects(bounds)].copy()
            w_patch = water[water.intersects(bounds)].copy()

            # RGB patch
            rgb = src.read([1, 2, 3], window=window)  # (3, H, W)
            rgb = np.moveaxis(rgb, 0, -1)  # (H, W, 3)

            # Višeklasna maska
            mask = rasterize_multiclass_mask(
                b_patch,
                v_patch,
                r_patch,
                w_patch,
                transform,
                (PATCH_SIZE, PATCH_SIZE),
            )

            # Sačuvaj RGB
            rgb_file = f"patch_{patch_id:05d}.npy"
            np.save(IMAGES_DIR / rgb_file, rgb)

            # Sačuvaj smoothed maske
            mask_file = f"patch_{patch_id:05d}.npy"
            np.save(MASKS_DIR / mask_file, mask.astype(np.uint8))

            smoothed = gaussian_label_smoothing(mask, sigma_px=2.0)
            sigma_dir = MASKS_DIR / "sigma_2"
            sigma_dir.mkdir(parents=True, exist_ok=True)
            np.save(sigma_dir / mask_file, smoothed)

            # Dodaj u listu
            patch_data.append(
                {
                    "patch_id": f"{patch_id:05d}",
                    "hex_id": hex_id,
                    "split": split,
                    "rgb_file": f"images/{rgb_file}",
                    "mask_file": f"masks/{mask_file}",
                }
            )

            patch_id += 1


print(f"Generated {patch_id} patches from {len(hex_gdf)} hexagons.")


# ============================
# dataset.csv
# ============================


df = pd.DataFrame(patch_data)
df.to_csv(PATCHES_DIR / "dataset.csv", index=False)
print("Saved dataset.csv")