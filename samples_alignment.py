from pathlib import Path

import geopandas as gpd

RAW_PATH = Path("data/processed/buildings.geojson")
OUTPUT_PATH = Path("data/processed/alignment_sample.geojson")

N_SAMPLE = 50
RANDOM_SEED = 42

buildings = gpd.read_file(RAW_PATH)

sample = buildings.sample(
    n=min(N_SAMPLE, len(buildings)),
    random_state=RANDOM_SEED
).copy()

sample["sample_id"] = range(1, len(sample) + 1)

sample.to_file(
    OUTPUT_PATH,
    driver="GeoJSON"
)

print(f"Selected {len(sample)} buildings")
print(f"Saved to: {OUTPUT_PATH}")