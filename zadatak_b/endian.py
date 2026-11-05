"""Eksplicitna kontrola redoslijeda bajtova (endianness) za numpy nizove.

x86 je little-endian, SPARC je big-endian. Isti float32 broj 1.0 je u memoriji:
    little-endian: 00 00 80 3F
    big-endian:    3F 80 00 00

Pravila koja ovaj modul sprovodi:
* na disk se uvijek piše u EKSPLICITNO navedenom redoslijedu (u ovom projektu: little-endian);
* prije predaje ONNX Runtime-u niz se uvijek pretvara u NATIVNI redoslijed mašine na kojoj radi.
  ONNX Runtime čita sirovu memoriju niza; ako dobije little-endian float32 na big-endian mašini,
  ne javlja grešku nego računa nad pogrešnim brojevima.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

NATIVE = sys.byteorder                      # "little" na x86, "big" na SPARC
OPPOSITE = "big" if NATIVE == "little" else "little"
_CODE = {"little": "<", "big": ">"}


def dtype_with_order(dtype, order: str) -> np.dtype:
    """numpy dtype sa eksplicitnim redoslijedom bajtova ("little" ili "big")."""
    if order not in _CODE:
        raise ValueError(f"nepoznat redoslijed bajtova: {order!r} (dozvoljeno: little, big)")
    return np.dtype(dtype).newbyteorder(_CODE[order])


def byteorder_of(arr: np.ndarray) -> str:
    """Stvarni redoslijed bajtova niza: "little", "big" ili "n/a" (npr. uint8, gdje redoslijed ne postoji)."""
    bo = arr.dtype.byteorder
    if bo == "|":
        return "n/a"
    if bo == "=":
        return NATIVE
    return "little" if bo == "<" else "big"


def to_order(arr: np.ndarray, order: str) -> np.ndarray:
    """Ista numerička vrijednost, bajtovi u traženom redoslijedu (kopija ako je potrebna)."""
    arr = np.asarray(arr)
    return np.ascontiguousarray(arr.astype(dtype_with_order(arr.dtype, order), copy=False))


def to_native(arr: np.ndarray) -> np.ndarray:
    """Ista numerička vrijednost u nativnom redoslijedu ove mašine; C-kontinualan niz."""
    arr = np.asarray(arr)
    out = np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("="), copy=False))
    assert out.dtype.isnative
    return out


def write_raw(arr: np.ndarray, path: Path, order: str) -> None:
    """Sirovi bajtovi (bez zaglavlja) u eksplicitnom redoslijedu; oblik i dtype se čuvaju u manifestu."""
    Path(path).write_bytes(to_order(arr, order).tobytes(order="C"))


def read_raw(path: Path, dtype, shape, order: str) -> np.ndarray:
    """Ispravno čitanje: bajtovi se tumače u redoslijedu u kom su zapisani, pa se pretvaraju u nativni."""
    a = np.frombuffer(Path(path).read_bytes(), dtype=dtype_with_order(dtype, order))
    return to_native(a.reshape(tuple(shape)))


def read_raw_naive(path: Path, dtype, shape) -> np.ndarray:
    """NAMJERNO pogrešno čitanje (za demonstraciju u radu): bajtovi se tumače kao nativni.

    Na mašini čiji redoslijed odgovara fajlu rezultat je tačan; na suprotnoj mašini su brojevi smeće.
    """
    a = np.frombuffer(Path(path).read_bytes(), dtype=np.dtype(dtype).newbyteorder("="))
    return a.reshape(tuple(shape)).copy()


def load_npy_native(path: Path) -> np.ndarray:
    """np.load poštuje redoslijed zapisan u .npy zaglavlju, ali vraća niz u TOM redoslijedu.

    Na SPARC-u se tako dobija little-endian niz koji numpy ispravno prikazuje, ali ONNX Runtime ne bi;
    zato se ovdje eksplicitno pretvara u nativni redoslijed.
    """
    return to_native(np.load(Path(path), allow_pickle=False))
