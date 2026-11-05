import geopandas as gpd

# Mapa širine kolovoza po OSM highway tagu, u metrima.
# Vrednosti su konzervativne procene (širina kolovoza, ne uključujući trotoare).
HIGHWAY_WIDTH_M = {
    "motorway": 12.0,
    "trunk": 10.0,
    "primary": 9.0,
    "secondary": 7.5,
    "tertiary": 6.5,
    "residential": 5.5,
    "unclassified": 5.0,
    "service": 3.5,
    "living_street": 4.5,
    "pedestrian": 2.5,
    "track": 3.0,
    "path": 1.5,
    "footway": 1.5,
    "cycleway": 1.5,
    "steps": 1.5,
}
DEFAULT_WIDTH_M = 5.0  # fallback za nepoznat/nedostajući highway tag

def buffer_roads(roads_gdf: gpd.GeoDataFrame, width_col="highway") -> gpd.GeoDataFrame:
    gdf = roads_gdf.copy()

    if gdf.crs is None or not gdf.crs.is_projected:
        raise ValueError(
            f"CRS mora biti projektovan (metri), trenutno: {gdf.crs}. "
            "Konvertuj u EPSG:32634 pre buffer-a."
        )

    original_geom_types = gdf.geometry.geom_type.value_counts()
    print("Geometrijski tipovi pre buffer-a:")
    print(original_geom_types)

    widths = gdf[width_col].map(HIGHWAY_WIDTH_M).fillna(DEFAULT_WIDTH_M)
    n_fallback = (~gdf[width_col].isin(HIGHWAY_WIDTH_M.keys())).sum()
    print(f"\n{n_fallback}/{len(gdf)} objekata koristi fallback širinu ({DEFAULT_WIDTH_M} m) "
          f"jer highway tag nije prepoznat ili nedostaje.")

    # buffer sa flat cap style-om (cap_style=2) da izbegneš okrugle "kapice"
    # na krajevima segmenata koje bi produžile put van njegove stvarne dužine
    gdf["geometry"] = gdf.geometry.buffer(widths / 2, cap_style=2)

    print("\nGeometrijski tipovi posle buffer-a:")
    print(gdf.geometry.geom_type.value_counts())

    return gdf


roads = gpd.read_file("data/processed/roads.geojson")
roads_buffered = buffer_roads(roads)
roads_buffered.to_file("data/processed/roads_buffered.geojson", driver="GeoJSON")