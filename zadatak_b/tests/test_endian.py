"""Redoslijed bajtova: konkretni bajtovi na disku, round-trip i namjerna greška.

Testovi ne zavise od mašine: na x86 i na SPARC64 moraju dati isti rezultat.
"""
import numpy as np
import pytest

from zadatak_b import endian


def test_one_float_bytes_on_disk(tmp_path):
    x = np.array([1.0], dtype=np.float32)
    endian.write_raw(x, tmp_path / "le.bin", "little")
    endian.write_raw(x, tmp_path / "be.bin", "big")
    assert (tmp_path / "le.bin").read_bytes() == bytes([0x00, 0x00, 0x80, 0x3F])
    assert (tmp_path / "be.bin").read_bytes() == bytes([0x3F, 0x80, 0x00, 0x00])


@pytest.mark.parametrize("order", ["little", "big"])
@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.uint8])
def test_raw_roundtrip_is_exact_and_native(tmp_path, order, dtype):
    x = (np.arange(2 * 3 * 4 * 5) * 7 - 50).reshape(2, 3, 4, 5).astype(dtype)
    endian.write_raw(x, tmp_path / "x.bin", order)
    y = endian.read_raw(tmp_path / "x.bin", np.dtype(dtype).name, x.shape, order)
    assert y.dtype.isnative and y.flags.c_contiguous
    np.testing.assert_array_equal(y, x)


def test_naive_read_of_opposite_order_is_wrong(tmp_path):
    x = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    endian.write_raw(x, tmp_path / "x.bin", endian.OPPOSITE)
    naive = endian.read_raw_naive(tmp_path / "x.bin", "float32", x.shape)
    assert not np.array_equal(naive, x), "naivno čitanje suprotnog redoslijeda mora dati druge brojeve"
    correct = endian.read_raw(tmp_path / "x.bin", "float32", x.shape, endian.OPPOSITE)
    np.testing.assert_array_equal(correct, x)


def test_naive_read_of_native_order_is_right(tmp_path):
    x = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    endian.write_raw(x, tmp_path / "x.bin", endian.NATIVE)
    np.testing.assert_array_equal(endian.read_raw_naive(tmp_path / "x.bin", "float32", x.shape), x)


@pytest.mark.parametrize("order", ["little", "big"])
def test_npy_keeps_declared_order_and_load_converts_to_native(tmp_path, order):
    x = np.random.default_rng(0).random((1, 3, 8, 8), dtype=np.float32)
    np.save(tmp_path / "x.npy", endian.to_order(x, order))
    raw = np.load(tmp_path / "x.npy")
    assert endian.byteorder_of(raw) == order, ".npy mora čuvati redoslijed iz zaglavlja"
    y = endian.load_npy_native(tmp_path / "x.npy")
    assert y.dtype.isnative and endian.byteorder_of(y) == endian.NATIVE
    np.testing.assert_array_equal(y, x)


def test_to_order_changes_bytes_not_values():
    x = np.array([1.5, -2.25, 3e-8], dtype=np.float32)
    le, be = endian.to_order(x, "little"), endian.to_order(x, "big")
    np.testing.assert_array_equal(le, be)
    assert le.tobytes() == be.byteswap().tobytes()
    assert endian.byteorder_of(le) == "little" and endian.byteorder_of(be) == "big"


def test_unknown_order_rejected():
    with pytest.raises(ValueError):
        endian.dtype_with_order(np.float32, "middle")
