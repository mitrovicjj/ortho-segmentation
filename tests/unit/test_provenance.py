"""Hash i manifest: promjena izlaza ili koda mora se vidjeti."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.config import Config
from src.provenance import Manifest, code_hash, sha256_dir, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[2]


def test_code_hash_changes_when_a_file_changes(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    before = code_hash(tmp_path)
    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert code_hash(tmp_path) != before


def test_code_hash_changes_when_a_file_is_added(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    before = code_hash(tmp_path)
    (tmp_path / "b.py").write_text("", encoding="utf-8")
    assert code_hash(tmp_path) != before


def test_directory_hash_uses_only_requested_pattern(tmp_path):
    (tmp_path / "a.npy").write_bytes(b"1")
    before = sha256_dir(tmp_path, "*.npy")
    (tmp_path / "b.txt").write_bytes(b"2")
    assert sha256_dir(tmp_path, "*.npy") == before


def test_write_json_replaces_nan_and_numpy_values(tmp_path):
    path = tmp_path / "x.json"
    write_json({"a": float("nan"), "b": np.int64(3), "c": (1, 2), "d": np.array([1.5])}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": None, "b": 3, "c": [1, 2], "d": [1.5]}


def test_manifest_records_seed_versions_and_code(tmp_path):
    manifest = Manifest(tmp_path, Config())
    manifest.save()
    data = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert data["seed"] == 42 and data["libraries"]["numpy"] == np.__version__ and len(data["code_hash"]) == 64


def test_manifest_registers_output_hash(tmp_path):
    manifest = Manifest(tmp_path, Config())
    (tmp_path / "x.csv").write_bytes(b"a\n1\n")
    manifest.register(tmp_path / "x.csv", "napomena")
    assert manifest.data["outputs"]["x.csv"] == {"sha256": sha256_file(tmp_path / "x.csv"), "bytes": 4, "note": "napomena"}


@pytest.mark.data
def test_default_config_is_the_frozen_v2_config():
    frozen = json.loads((ROOT / "outputs" / "dataset_v2" / "manifest.json").read_text(encoding="utf-8"))
    assert Config().manifest_snapshot() == frozen["config"]
