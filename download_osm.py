from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds
import osmnx as ox

raster_path = r"C:\Users\Administrator\Desktop\py\osm-orthophoto-segmentation\campus.tif"
out_dir = Path("data")
out_dir.mkdir(exist_ok=True)

with rasterio.open(raster_path) as src:
    crs = src.crs
    bounds = src.bounds
    width = src.width
    height = src.height
    count = src.count
    res = src.res

    print("CRS:", crs)
    print("Bounds:", bounds)
    print("Width:", width)
    print("Height:", height)
    print("Bands:", count)
    print("Resolution:", res)

    bbox_wgs84 = transform_bounds(
        crs, "EPSG:4326",
        bounds.left, bounds.bottom, bounds.right, bounds.top
    )
    west, south, east, north = bbox_wgs84

print("WGS84 bbox:", bbox_wgs84)

bbox = (west, south, east, north)

buildings = ox.features.features_from_bbox(bbox=bbox, tags={"building": True})
buildings = buildings.to_crs(crs)
buildings.to_file(out_dir / "buildings.geojson", driver="GeoJSON")

roads = ox.features.features_from_bbox(bbox=bbox, tags={"highway": True})
roads = roads.to_crs(crs)
roads.to_file(out_dir / "roads.geojson", driver="GeoJSON")

water_tags = {
    "water": True,
    "natural": ["water", "wetland"],
    "waterway": True
}
water = ox.features.features_from_bbox(bbox=bbox, tags=water_tags)
water = water.to_crs(crs)
water.to_file(out_dir / "water.geojson", driver="GeoJSON")

veg_tags = {
    "landuse": ["forest", "grass", "meadow", "park"],
    "leisure": ["park"],
    "natural": ["wood"],
    "wood": True
}
vegetation = ox.features.features_from_bbox(bbox=bbox, tags=veg_tags)
vegetation = vegetation.to_crs(crs)
vegetation.to_file(out_dir / "vegetation.geojson", driver="GeoJSON")

print("Saved to:", out_dir.resolve())