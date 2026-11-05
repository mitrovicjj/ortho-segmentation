"""Inference i poređenje platformi na malom modelu.

Ključni test: ulaz pročitan BEZ konverzije redoslijeda bajtova mora pasti na poređenju, a ispravno
pročitan mora proći. Fajlovi se pišu u redoslijedu suprotnom od mašine, pa test isto radi na x86 i SPARC-u.
"""
import json

import numpy as np
import pytest

from zadatak_b import common, compare, endian, infer


def _run(model, inputs, out, fmt="npy", label="test"):
    return infer.run(model, inputs, out, input_format=fmt, platform_label=label)


def test_outputs_are_little_endian_and_match_direct_numpy(tmp_path, tiny_model, tiny_inputs):
    onnx = pytest.importorskip("onnx")
    from onnx import numpy_helper
    inputs, arrays = tiny_inputs
    _run(tiny_model, inputs, tmp_path / "out")
    m = common.read_json(tmp_path / "out" / common.OUTPUTS_MANIFEST)
    init = {t.name: numpy_helper.to_array(t) for t in onnx.load(str(tiny_model)).graph.initializer}
    w, b = init["W"][:, :, 0, 0].astype(np.float64), init["B"].astype(np.float64)
    for it in m["items"]:
        raw = np.load(tmp_path / "out" / it["logits"])
        assert endian.byteorder_of(raw) == "little", "izlazi se uvijek snimaju kao little-endian"
        x = arrays[it["patch_id"]][0].astype(np.float64)
        ref = np.einsum("oc,chw->ohw", w, x) + b[:, None, None]  # 1x1 konvolucija računata ručno
        np.testing.assert_allclose(endian.to_native(raw)[0], ref, atol=1e-4)
        np.testing.assert_array_equal(np.load(tmp_path / "out" / it["pred"]), ref.argmax(0))


def test_same_platform_formats_agree(tmp_path, tiny_model, tiny_inputs):
    inputs, _ = tiny_inputs
    _run(tiny_model, inputs, tmp_path / "a", "npy")
    _run(tiny_model, inputs, tmp_path / "b", "raw")
    rep = compare.compare_dirs(tmp_path / "a", tmp_path / "b")
    assert rep["summary"]["ok"] and rep["summary"]["max_abs_diff"] == 0.0


def test_missing_byteswap_is_caught(tmp_path, tiny_model, tiny_inputs_opposite):
    inputs, _ = tiny_inputs_opposite
    _run(tiny_model, inputs, tmp_path / "ok", "raw")
    _run(tiny_model, inputs, tmp_path / "naive", "raw-naive")
    rep = compare.compare_dirs(tmp_path / "ok", tmp_path / "naive")
    assert not rep["summary"]["ok"], "izostavljena konverzija bajtova mora pasti na poređenju"


def test_compare_flags_perturbed_logits_and_exit_code(tmp_path, tiny_model, tiny_inputs):
    inputs, _ = tiny_inputs
    _run(tiny_model, inputs, tmp_path / "ref")
    _run(tiny_model, inputs, tmp_path / "cand")
    m = common.read_json(tmp_path / "cand" / common.OUTPUTS_MANIFEST)
    p = tmp_path / "cand" / m["items"][0]["logits"]
    np.save(p, endian.to_order(endian.load_npy_native(p) + np.float32(0.5), "little"))
    out = tmp_path / "rep.json"
    code = compare.main(["--reference", str(tmp_path / "ref"), "--candidate", str(tmp_path / "cand"), "--out", str(out)])
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1 and rep["summary"]["n_ok"] == rep["summary"]["n_patches"] - 1


def test_compare_refuses_different_models(tmp_path, tiny_model, tiny_inputs):
    from zadatak_b.tests.conftest import make_tiny_model
    inputs, _ = tiny_inputs
    other = make_tiny_model(tmp_path / "other.onnx", seed=1)
    _run(tiny_model, inputs, tmp_path / "a")
    _run(other, inputs, tmp_path / "b")
    with pytest.raises(ValueError, match="model_sha256"):
        compare.compare_dirs(tmp_path / "a", tmp_path / "b")


def test_existing_outputs_not_overwritten(tmp_path, tiny_model, tiny_inputs):
    inputs, _ = tiny_inputs
    _run(tiny_model, inputs, tmp_path / "out")
    with pytest.raises(SystemExit):
        _run(tiny_model, inputs, tmp_path / "out")


def test_onnx_report_hash_is_enforced(tmp_path, tiny_model, tiny_inputs):
    good = tmp_path / "report_ok.json"
    common.write_json({"seed": 3, "files": {tiny_model.name: {"ok": True, "sha256": common.sha256_file(tiny_model)}}}, good)
    assert common.model_info(tiny_model, good)["training_seed"] == 3
    bad = tmp_path / "report_bad.json"
    common.write_json({"files": {tiny_model.name: {"ok": True, "sha256": "0" * 64}}}, bad)
    with pytest.raises(ValueError, match="hash"):
        common.model_info(tiny_model, bad)
    failed = tmp_path / "report_failed.json"
    common.write_json({"files": {tiny_model.name: {"ok": False, "sha256": common.sha256_file(tiny_model)}}}, failed)
    with pytest.raises(ValueError, match="verifikaciju"):
        common.model_info(tiny_model, failed)
