import geopandas as gpd

FILES = [
    "buildings.geojson",
    "roads.geojson",
    "vegetation.geojson",
    "water.geojson",
]

for file in FILES:
    path = f"data/{file}"

    gdf = gpd.read_file(path)

    print(f"\n{'=' * 60}")
    print(file)
    print(f"{'=' * 60}")

    print("Rows:", len(gdf))
    print("CRS:", gdf.crs)
    print("Geometry types:")
    print(gdf.geometry.geom_type.value_counts())
    print("\nColumns:")
    print(gdf.columns.tolist())
    print("\nFirst rows:")
    print(gdf.head(3))