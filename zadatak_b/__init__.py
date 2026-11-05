"""Zadatak B: prenos ONNX inference-a na SPARC64 (QEMU) i mjerenje skaliranja niti.

Moduli koji se pokreću i na SPARC-u (bench, infer, endian, common, topology) zavise samo od
standardne biblioteke, numpy-ja i onnxruntime-a, jer u Debian sparc64 okruženju nema PyTorch-a.
"""
