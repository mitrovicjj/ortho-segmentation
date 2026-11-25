"""Paket za Colab: tačno train/val/test patchevi i metapodaci, bez prstena, i bez prepisivanja postojećeg paketa."""
from __future__ import annotations

import zipfile

import pandas as pd
import pytest

from src.pack import META_FILES, make_pack


def _dataset(root):
    root.mkdir(parents=True)
    rows = []
    for pid, split, soft in (("a", "train", "masks_soft_sigma2/a.npy"), ("b", "val", ""), ("c", "test", ""), ("d", "buffer", "")):
        rows.append(dict(patch_id=pid, split=split, image_file=f"images/{pid}.npy", mask_file=f"masks/{pid}.npy", soft_mask_file=soft))
    pd.DataFrame(rows).to_csv(root / "patches.csv", index=False)
    for rel in [m for m in META_FILES if m != "patches.csv"] + [f"{d}/{p}.npy" for d in ("images", "masks") for p in "abcd"] + ["masks_soft_sigma2/a.npy"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")
    return root


def test_pack_contains_used_patches_and_metadata_but_not_the_buffer(tmp_path):
    root = _dataset(tmp_path / "ds")
    info = make_pack(root, tmp_path / "pack.zip")
    names = set(zipfile.ZipFile(tmp_path / "pack.zip").namelist())
    assert set(META_FILES) <= names and "masks_soft_sigma2/a.npy" in names
    assert {"images/b.npy", "masks/c.npy"} <= names and not any("/d.npy" in n for n in names)
    assert info["files"] == len(names) and len(info["sha256"]) == 64


def test_pack_refuses_to_overwrite(tmp_path):
    root = _dataset(tmp_path / "ds")
    (tmp_path / "pack.zip").write_bytes(b"stari paket")
    with pytest.raises(FileExistsError):
        make_pack(root, tmp_path / "pack.zip")


def test_pack_fails_when_a_file_is_missing(tmp_path):
    root = _dataset(tmp_path / "ds")
    (root / "masks" / "b.npy").unlink()
    with pytest.raises(AssertionError):
        make_pack(root, tmp_path / "pack.zip")
