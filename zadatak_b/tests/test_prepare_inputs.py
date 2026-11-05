"""Priprema ulaza: samo val skup, deterministički izbor, ista priprema kao u treningu, ispravni hashevi."""
import csv
import json

import numpy as np
import pytest

from zadatak_b import common, endian, prepare_inputs

SPLITS = ["train"] * 6 + ["val"] * 5 + ["test"] * 5 + ["buffer"] * 3


def fake_dataset(root, hw=8):
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(1)
    rows = []
    for i, split in enumerate(SPLITS):
        pid = f"891e1b12ac7ffff_{i:06d}_000000"
        np.save(root / "images" / f"{pid}.npy", rng.integers(0, 256, size=(hw, hw, 3), dtype=np.uint8))
        rows.append(dict(patch_id=pid, split=split, image_file=f"images/{pid}.npy"))
    with open(root / "patches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["patch_id", "split", "image_file"])
        w.writeheader()
        w.writerows(rows)
    (root / "manifest.json").write_text(json.dumps(
        {"seed": 42, "inputs": {"campus.tif": {"crs": "EPSG:32634", "sha256": "abc", "res_m": 0.1}}}), encoding="utf-8")
    return {r["patch_id"]: r["split"] for r in rows}


def test_only_val_and_deterministic(tmp_path):
    splits = fake_dataset(tmp_path)
    a = prepare_inputs.select_val_patches(tmp_path / "patches.csv", 3, seed=7)
    b = prepare_inputs.select_val_patches(tmp_path / "patches.csv", 3, seed=7)
    assert [r["patch_id"] for r in a] == [r["patch_id"] for r in b]
    assert all(splits[r["patch_id"]] == "val" for r in a)
    every_val = prepare_inputs.select_val_patches(tmp_path / "patches.csv", 5, seed=0)
    assert {r["patch_id"] for r in every_val} == {p for p, s in splits.items() if s == "val"}
    with pytest.raises(ValueError):
        prepare_inputs.select_val_patches(tmp_path / "patches.csv", 6, seed=0)   # val ima 5; test se ne smije uzeti


def test_rgb_to_input_matches_training_preprocessing():
    rgb = np.array([[[0, 128, 255]]], dtype=np.uint8)
    x = prepare_inputs.rgb_to_input(rgb)
    assert x.shape == (1, 3, 1, 1) and x.dtype == np.float32
    np.testing.assert_array_equal(x.ravel(), np.array([0, 128, 255], dtype=np.float32) / np.float32(255))
    with pytest.raises(ValueError):
        prepare_inputs.rgb_to_input(rgb.astype(np.float32))


def test_main_writes_files_hashes_and_provenance(tmp_path):
    fake_dataset(tmp_path / "ds")
    out = tmp_path / "inputs"
    assert prepare_inputs.main(["--data-root", str(tmp_path / "ds"), "--n", "3", "--seed", "0",
                                "--patch", "8", "--out", str(out)]) == 0
    m, _ = common.load_inputs_manifest(out)
    assert m["split"] == "val" and m["selection_seed"] == 0 and m["n"] == 3
    assert m["crs"] == "EPSG:32634" and m["dataset_seed"] == 42 and m["raster_sha256"] == "abc"
    for it in m["items"]:
        src = np.load(tmp_path / "ds" / it["source_image_file"])
        expected = prepare_inputs.rgb_to_input(src)
        assert common.sha256_file(out / it["npy"]) == it["npy_sha256"]
        assert common.sha256_file(out / it["raw"]) == it["raw_sha256"]
        assert endian.byteorder_of(np.load(out / it["npy"])) == "little"
        assert (out / it["raw"]).stat().st_size == expected.nbytes
        for fmt in ("npy", "raw"):
            np.testing.assert_array_equal(common.load_input(out, it, fmt), expected)
    with pytest.raises(SystemExit):                       # postojeći ulazi se ne prepisuju
        prepare_inputs.main(["--data-root", str(tmp_path / "ds"), "--n", "3", "--patch", "8", "--out", str(out)])


def test_tampered_input_is_detected(tmp_path, tiny_inputs):
    d, _ = tiny_inputs
    m, _ = common.load_inputs_manifest(d)
    it = m["items"][0]
    data = bytearray((d / it["raw"]).read_bytes())
    data[0] ^= 0xFF
    (d / it["raw"]).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="hash"):
        common.load_input(d, it, "raw")
