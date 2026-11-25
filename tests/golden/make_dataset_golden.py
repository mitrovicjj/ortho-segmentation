"""Jednokratno, pri zamrzavanju nove verzije skupa: upisuje `tests/golden/<ime>.json` iz gotovog skupa.

Ne pokreće se da bi test prošao. Pokreće se samo jednom, odmah poslije pravljenja i provjere skupa, i u istom
commitu se navodi razlog (vidi README.md u ovom direktorijumu).

    python tests/golden/make_dataset_golden.py outputs/dataset_v3 tests/golden/dataset_v3.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

FILES = ["patches.csv", "splits.csv", "cleaning_decisions.csv", "leakage_report.json", "alignment/tolerances.json",
         "layers/buildings.geojson", "layers/roads.geojson", "layers/vegetation.geojson", "layers/water.geojson",
         "layers/ignore.geojson", "osm_raw/buildings.geojson", "osm_raw/roads.geojson", "osm_raw/water.geojson",
         "osm_raw/vegetation.geojson"]
DIRS = ("images", "masks", "masks_soft_sigma2")


def build(ds):
    ds = Path(ds)
    manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    leak = json.loads((ds / "leakage_report.json").read_text(encoding="utf-8"))
    with open(ds / "outputs_hashes.csv", encoding="utf-8") as f:
        hashes = {r["path"]: r["sha256"] for r in csv.DictReader(f)}
    with open(ds / "patches.csv", encoding="utf-8") as f:
        patches = list(csv.DictReader(f))
    return {
        "_source": f"{ds.as_posix()}: manifest.json, outputs_hashes.csv, leakage_report.json, patches.csv",
        "_created_from_manifest_utc": manifest["created_utc"],
        "_dataset_hash_for_reference_only": manifest["derived"]["dataset_hash"],
        "_code_hash": manifest["code_hash"],
        "seed": manifest["seed"],
        "crs": manifest["inputs"]["campus.tif"]["crs"],
        "libraries": manifest["libraries"],
        "config": manifest["config"],
        "inputs": {"campus.tif": manifest["inputs"]["campus.tif"]["sha256"]},
        "files": {name: hashes[name] for name in FILES},
        "directories": {d: hashes[f"{d}/ (hash direktorijuma)"] for d in DIRS if f"{d}/ (hash direktorijuma)" in hashes},
        "mask_hash_final": leak["mask_hash_final"],
        "counts": {"patches_per_split": dict(Counter(r["split"] for r in patches)),
                   "smoothed_train_patches": sum(r["label_type"] == "smoothed" for r in patches)},
    }


def main():
    ds, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"{out} već postoji; golden vrijednosti se ne prepisuju")
    out.write_text(json.dumps(build(ds), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("upisano:", out)


if __name__ == "__main__":
    main()
