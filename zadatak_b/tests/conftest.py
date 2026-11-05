"""Zajednički fixture-i: mali ONNX model (1x1 konvolucija, 3 -> 5 kanala) i mali skup ulaza.

Mali model ima isti interfejs kao pravi (ulaz 'image' [1,3,H,W], izlaz 'logits' [1,5,H,W]), pa testovi
provjeravaju cijeli tok bez čekanja na pravi SegFormer. Na SPARC-u isti testovi rade na big-endian mašini.
"""
from __future__ import annotations

import numpy as np
import pytest

from zadatak_b import endian, prepare_inputs

HW = 16


def make_tiny_model(path, hw=HW, seed=0):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    w = numpy_helper.from_array(rng.normal(size=(5, 3, 1, 1)).astype(np.float32), name="W")
    b = numpy_helper.from_array(rng.normal(size=(5,)).astype(np.float32), name="B")
    graph = helper.make_graph(
        [helper.make_node("Conv", ["image", "W", "B"], ["logits"])], "tiny",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, hw, hw])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 5, hw, hw])], initializer=[w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8                                   # kompatibilno i sa starijim onnxruntime verzijama
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def make_inputs(out_dir, n=3, hw=HW, raw_order="little", seed=0):
    rng = np.random.default_rng(seed)
    arrays = {f"p{i:02d}": prepare_inputs.rgb_to_input(rng.integers(0, 256, size=(hw, hw, 3), dtype=np.uint8))
              for i in range(n)}
    prepare_inputs.write_inputs(arrays, out_dir, dict(selection_seed=seed, split="val"), raw_order=raw_order)
    return arrays


@pytest.fixture
def tiny_model(tmp_path):
    pytest.importorskip("onnxruntime")
    return make_tiny_model(tmp_path / "tiny.onnx")


@pytest.fixture
def tiny_inputs(tmp_path):
    d = tmp_path / "inputs"
    return d, make_inputs(d)


@pytest.fixture
def tiny_inputs_opposite(tmp_path):
    """Sirovi fajlovi u redoslijedu SUPROTNOM od ove mašine: naivno čitanje mora dati pogrešne brojeve."""
    d = tmp_path / "inputs_opp"
    return d, make_inputs(d, raw_order=endian.OPPOSITE)
