"""Paket skupa za Colab: samo patchevi train/val/test i metapodaci, sa istim relativnim putanjama.

Isti sadržaj kao `make_pack` u notebooku treninga (sekcija 0b), da notebook radi i sa v3. Prsten (`buffer`),
`osm_cache` i slike iz `figures/` ne ulaze u paket.

    python -m src.pack outputs/dataset_v3 outputs/dataset_v3_pack.zip
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd

from src.provenance import sha256_file

META_FILES = ["patches.csv", "splits.csv", "cleaning_decisions.csv", "manifest.json", "leakage_report.json", "dataset_card.md",
              "outputs_hashes.csv", "coverage.json", "alignment/tolerances.json"]


def pack_files(root):
    df = pd.read_csv(root / "patches.csv", dtype={"patch_id": str})
    files = list(META_FILES)
    for r in df[df.split.isin(["train", "val", "test"])].itertuples(index=False):
        files += [r.image_file, r.mask_file] + ([r.soft_mask_file] if isinstance(r.soft_mask_file, str) and r.soft_mask_file else [])
    return files


def make_pack(root, zip_path):
    root, zip_path = Path(root), Path(zip_path)
    if zip_path.exists():
        raise FileExistsError(f"{zip_path} već postoji; obriši ga ručno ako treba novi paket")
    files = pack_files(root)
    missing = [f for f in files if not (root / f).exists()]
    assert not missing, f"nedostaju fajlovi za paket: {missing[:5]} ... ({len(missing)})"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for f in files:
            z.write(root / f, f)
    with zipfile.ZipFile(zip_path) as z:
        assert sorted(z.namelist()) == sorted(files) and z.testzip() is None, "paket nije ispravan"
    return dict(files=len(files), gb=round(zip_path.stat().st_size / 1e9, 3), sha256=sha256_file(zip_path))


if __name__ == "__main__":
    print(make_pack(sys.argv[1], sys.argv[2]))
