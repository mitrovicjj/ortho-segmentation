from pathlib import Path

import geopandas as gpd


RAW_DIR = Path("data")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ROAD_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
}


def elongation_ratio(geom):
    rect = geom.minimum_rotated_rectangle
    if rect.is_empty:
        return float("inf")

    coords = list(rect.exterior.coords)
    edges = []
    for i in range(4):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        dx = x2 - x1
        dy = y2 - y1
        edges.append((dx * dx + dy * dy) ** 0.5)

    edges = sorted(edges)
    if edges[0] == 0:
        return float("inf")
    return edges[-1] / edges[0]


def clean_buildings():
    gdf = gpd.read_file(RAW_DIR / "buildings.geojson")
    print("\n=== BUILDINGS ===")
    print("Initial:", len(gdf))

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf.geometry.geom_type == "Polygon"].copy()
    print("After geometry:", len(gdf))

    gdf = gdf[gdf["building"].notna()].copy()
    print("After building tag:", len(gdf))

    gdf = gdf[gdf.is_valid].copy()
    print("After valid geometry:", len(gdf))

    gdf["area_m2"] = gdf.geometry.area
    gdf["elongation_ratio"] = gdf.geometry.apply(elongation_ratio)

    gdf = gdf[gdf["area_m2"] >= 20].copy()
    print("After area >= 20 m²:", len(gdf))

    gdf = gdf[gdf["elongation_ratio"] <= 10].copy()
    print("After elongation <= 10:", len(gdf))

    return gdf


def clean_vegetation():
    gdf = gpd.read_file(RAW_DIR / "vegetation.geojson")
    print("\n=== VEGETATION ===")
    print("Initial:", len(gdf))

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf.geometry.geom_type == "Polygon"].copy()
    print("After geometry:", len(gdf))

    mask = (
        gdf["landuse"].isin({"grass", "forest"})
        | (gdf["natural"] == "wood")
        | (gdf["leisure"] == "park")
    )
    gdf = gdf[mask].copy()
    print("After vegetation tag:", len(gdf))

    gdf = gdf[gdf.is_valid].copy()
    print("After valid geometry:", len(gdf))

    gdf["area_m2"] = gdf.geometry.area
    gdf["elongation_ratio"] = gdf.geometry.apply(elongation_ratio)

    gdf = gdf[gdf["area_m2"] >= 20].copy()
    print("After area >= 20 m²:", len(gdf))

    gdf = gdf[gdf["elongation_ratio"] <= 10].copy()
    print("After elongation <= 10:", len(gdf))

    return gdf


def clean_roads():
    gdf = gpd.read_file(RAW_DIR / "roads.geojson")
    print("\n=== ROADS ===")
    print("Initial:", len(gdf))

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf.geometry.geom_type == "LineString"].copy()
    print("After geometry:", len(gdf))

    gdf = gdf[gdf["highway"].isin(ROAD_HIGHWAYS)].copy()
    print("After highway tag:", len(gdf))

    gdf = gdf[gdf.is_valid].copy()
    print("After valid geometry:", len(gdf))

    gdf["length_m"] = gdf.geometry.length
    print("Total length m:", gdf["length_m"].sum())

    return gdf


def clean_water():
    gdf = gpd.read_file(RAW_DIR / "water.geojson")
    print("\n=== WATER ===")
    print("Initial:", len(gdf))

    gdf = gdf[gdf.geometry.notna()].copy()
    print("After non-null geometry:", len(gdf))

    polygon_water = (
        (gdf.geometry.geom_type == "Polygon")
        & gdf["natural"].isin({"water", "wetland"})
    )

    line_water = (
        (gdf.geometry.geom_type == "LineString")
        & gdf["waterway"].isin({"river", "canal", "drain"})
    )

    gdf = gdf[polygon_water | line_water].copy()
    print("After water tag:", len(gdf))

    gdf = gdf[gdf.is_valid].copy()
    print("After valid geometry:", len(gdf))

    polygon_mask = gdf.geometry.geom_type == "Polygon"
    if polygon_mask.any():
        gdf.loc[polygon_mask, "area_m2"] = gdf.loc[polygon_mask].geometry.area
        gdf.loc[polygon_mask, "elongation_ratio"] = gdf.loc[polygon_mask].geometry.apply(elongation_ratio)

        gdf = gdf[
            (~polygon_mask)
            | (
                (gdf["area_m2"] >= 20)
                & (gdf["elongation_ratio"] <= 10)
            )
        ].copy()

        print("After area/elongation on polygons:", len(gdf))

    return gdf


def save_layer(gdf, name):
    output = PROCESSED_DIR / f"{name}.geojson"
    gdf.to_file(output, driver="GeoJSON")
    print(f"Saved {name}: {len(gdf)} features -> {output}")


if __name__ == "__main__":
    buildings = clean_buildings()
    vegetation = clean_vegetation()
    roads = clean_roads()
    water = clean_water()

    save_layer(buildings, "buildings")
    save_layer(vegetation, "vegetation")
    save_layer(roads, "roads")
    save_layer(water, "water")