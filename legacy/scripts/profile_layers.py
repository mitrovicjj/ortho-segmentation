import geopandas as gpd

LAYERS = {
    "buildings": {
        "file": "data/buildings.geojson",
        "columns": [
            "building",
            "building:use",
            "amenity",
            "shop",
            "office",
            "leisure",
            "tourism",
        ],
    },
    "roads": {
        "file": "data/roads.geojson",
        "columns": [
            "highway",
            "surface",
            "lanes",
            "maxspeed",
            "oneway",
            "sidewalk",
            "cycleway",
            "bridge",
            "tunnel",
        ],
    },
    "vegetation": {
        "file": "data/vegetation.geojson",
        "columns": [
            "landuse",
            "natural",
            "leisure",
            "leaf_type",
            "boundary",
        ],
    },
    "water": {
        "file": "data/water.geojson",
        "columns": [
            "water",
            "waterway",
            "natural",
            "wetland",
        ],
    },
}


for layer_name, config in LAYERS.items():
    print(f"\n{'=' * 70}")
    print(layer_name.upper())
    print(f"{'=' * 70}")

    gdf = gpd.read_file(config["file"])

    for column in config["columns"]:
        if column not in gdf.columns:
            continue

        print(f"\n--- {column} ---")
        print(gdf[column].value_counts(dropna=False).head(30))