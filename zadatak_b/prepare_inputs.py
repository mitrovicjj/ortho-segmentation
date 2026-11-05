"""Priprema ulaza za Zadatak B (radi se jednom, na x86).

Bira N patcheva ISKLJUČIVO iz val skupa (test skup se ne dira), primjenjuje istu pripremu kao trening
(RGB uint8 HWC -> float32 NCHW / 255; ImageNet normalizacija je unutar ONNX grafa) i snima svaki ulaz
dvaput, oba puta u eksplicitnom redoslijedu bajtova:
  <patch_id>.npy     .npy fajl, little-endian ('<f4'); redoslijed je zapisan u zaglavlju
  <patch_id>.le.bin  sirovi bajtovi, little-endian; oblik/dtype/redoslijed su samo u manifestu

Upotreba:
  python -m zadatak_b.prepare_inputs --data-root outputs/dataset_v2 --n 20 --seed 0
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import common, endian

DISK_ORDER = "little"          # redoslijed u kom se ulazi pišu na disk
SPLIT = "val"                  # jedini dozvoljeni izvor ulaza


def select_val_patches(patches_csv: Path, n: int, seed: int) -> list[dict]:
    """Deterministički izbor n val patcheva (sortirano po patch_id, pa rng izbor bez ponavljanja)."""
    with open(patches_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == SPLIT]
    rows.sort(key=lambda r: r["patch_id"])
    if n > len(rows):
        raise ValueError(f"traženo {n} patcheva, a val skup ima {len(rows)}")
    idx = np.sort(np.random.default_rng(seed).choice(len(rows), size=n, replace=False))
    chosen = [rows[i] for i in idx]
    assert all(r["split"] == SPLIT for r in chosen), "ulazi smiju biti samo iz val skupa"
    return chosen


def rgb_to_input(rgb: np.ndarray) -> np.ndarray:
    """Isto kao OrthoDataset u notebooku: permute(2,0,1).float() / 255, plus batch dimenzija."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"očekivan RGB uint8 oblika (H, W, 3), dobijeno {rgb.dtype} {rgb.shape}")
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]).astype(np.float32) / np.float32(255.0)
    assert x.dtype == np.float32
    return x


def write_inputs(arrays: dict, out_dir: Path, meta: dict, raw_order: str = DISK_ORDER) -> Path:
    """Snima ulaze (.npy little-endian + sirovi .bin) i manifest sa hashevima. Vraća putanju manifesta."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = {"little": "le", "big": "be"}[raw_order]
    items = []
    for pid, x in arrays.items():
        npy, raw = f"{pid}.npy", f"{pid}.{suffix}.bin"
        np.save(out_dir / npy, endian.to_order(x, DISK_ORDER), allow_pickle=False)
        endian.write_raw(x, out_dir / raw, raw_order)
        items.append(dict(patch_id=pid, npy=npy, npy_sha256=common.sha256_file(out_dir / npy),
                          raw=raw, raw_sha256=common.sha256_file(out_dir / raw),
                          dtype=str(x.dtype.newbyteorder("=").name), shape=list(x.shape),
                          npy_byteorder=DISK_ORDER, raw_byteorder=raw_order, **meta.get("per_item", {}).get(pid, {})))
    manifest = {k: v for k, v in meta.items() if k != "per_item"}
    manifest.update(items=items, env=common.env_info())
    path = out_dir / common.INPUTS_MANIFEST
    common.write_json(manifest, path)
    return path


def _dataset_provenance(data_root: Path) -> dict:
    """Seed, CRS i hash ulaznog rastera iz manifesta dataseta (pravilo: loguju se uz svaki izlaz)."""
    out = {"patches_csv_sha256": common.sha256_file(data_root / "patches.csv")}
    mpath = data_root / "manifest.json"
    if mpath.is_file():
        m = common.read_json(mpath)
        out["dataset_manifest_sha256"] = common.sha256_file(mpath)
        out["dataset_seed"] = m.get("seed")
        for name, inp in (m.get("inputs") or {}).items():
            if isinstance(inp, dict) and inp.get("crs"):
                out.update(crs=inp["crs"], raster=name, raster_sha256=inp.get("sha256"), gsd_m=inp.get("res_m"))
                break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path("outputs/dataset_v2"))
    ap.add_argument("--n", type=int, default=20, help="broj val patcheva")
    ap.add_argument("--seed", type=int, default=0, help="seed za izbor patcheva")
    ap.add_argument("--patch", type=int, default=640, help="očekivana veličina patcha u pikselima")
    ap.add_argument("--out", type=Path, default=Path("zadatak_b/data/inputs"))
    a = ap.parse_args(argv)

    if (a.out / common.INPUTS_MANIFEST).exists():
        raise SystemExit(f"{a.out} već sadrži ulaze; obriši folder ručno ako ih zaista želiš ponovo napraviti")
    rows = select_val_patches(a.data_root / "patches.csv", a.n, a.seed)
    arrays, per_item = {}, {}
    for r in rows:
        src = a.data_root / r["image_file"]
        rgb = np.load(src, allow_pickle=False)
        if rgb.shape[:2] != (a.patch, a.patch):
            raise ValueError(f"{src}: oblik {rgb.shape}, očekivano ({a.patch}, {a.patch}, 3)")
        arrays[r["patch_id"]] = rgb_to_input(rgb)
        per_item[r["patch_id"]] = dict(source_image_file=r["image_file"], source_sha256=common.sha256_file(src))
    meta = dict(created_utc=common.utc_now(), split=SPLIT, n=a.n, selection_seed=a.seed, data_root=str(a.data_root),
                preprocessing="RGB uint8 HWC -> float32 NCHW / 255; ImageNet normalizacija je u ONNX grafu",
                per_item=per_item, **_dataset_provenance(a.data_root))
    path = write_inputs(arrays, a.out, meta)
    print(f"{len(arrays)} val ulaza -> {a.out}  (manifest sha256 {common.sha256_file(path)[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
