"""Poredi izlaze dvije platforme (npr. SPARC64 u QEMU-u naspram x86) za iste ulaze i isti model.

Mjere po patchu: maksimalna i srednja apsolutna razlika logita, slaganje argmax-a (udio piksela sa
istom klasom) i broj piksela po klasi na obje strane. Izlazni kod je 1 ako bilo koji patch pređe
toleranciju, pa se skripta može koristiti kao provjera.

Male razlike logita su očekivane: x86 koristi AVX kernele, SPARC generički kod, pa se sabiranja rade
drugim redom. Velike razlike znače grešku (npr. izostavljena konverzija redoslijeda bajtova).

Upotreba:
  python -m zadatak_b.compare --reference zadatak_b/results/outputs_x86 \
      --candidate zadatak_b/results/outputs_sparc --out zadatak_b/results/compare_sparc_vs_x86.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import common, endian


def _load_outputs(d: Path) -> tuple[dict, dict]:
    m = common.read_json(Path(d) / common.OUTPUTS_MANIFEST)
    return m, {it["patch_id"]: it for it in m["items"]}


def compare_dirs(reference, candidate, max_abs=1e-2, min_agreement=0.999, n_classes=4) -> dict:
    # n_classes = 4: radni model je v3 (0 background, 1 building, 2 road, 3 water); koristi se samo za brojanje piksela po klasi
    mr, ir = _load_outputs(reference)
    mc, ic = _load_outputs(candidate)
    for key in ("model_sha256", "inputs_manifest_sha256"):
        if mr.get(key) != mc.get(key):
            raise ValueError(f"{key} se razlikuje: poređenje nema smisla (isti model i isti ulazi su obavezni)")
    common_ids = sorted(set(ir) & set(ic))
    if not common_ids:
        raise ValueError("nema zajedničkih patcheva za poređenje")
    per_patch = []
    for pid in common_ids:
        a = endian.load_npy_native(Path(reference) / ir[pid]["logits"]).astype(np.float64)
        b = endian.load_npy_native(Path(candidate) / ic[pid]["logits"]).astype(np.float64)
        if a.shape != b.shape:
            raise ValueError(f"{pid}: oblici se razlikuju {a.shape} vs {b.shape}")
        finite = bool(np.isfinite(b).all())
        d = np.abs(a - b) if finite else np.full(a.shape, np.inf)
        pa, pb = a[0].argmax(0), b[0].argmax(0)
        agree = float((pa == pb).mean())
        ok = finite and float(d.max()) <= max_abs and agree >= min_agreement
        per_patch.append(dict(patch_id=pid, max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
                              argmax_agreement=agree, finite=finite, ok=ok,
                              ref_class_px=np.bincount(pa.ravel(), minlength=n_classes).tolist(),
                              cand_class_px=np.bincount(pb.ravel(), minlength=n_classes).tolist()))
    summary = dict(n_patches=len(per_patch), n_ok=sum(p["ok"] for p in per_patch),
                   max_abs_diff=max(p["max_abs_diff"] for p in per_patch),
                   mean_abs_diff=float(np.mean([p["mean_abs_diff"] for p in per_patch])),
                   min_argmax_agreement=min(p["argmax_agreement"] for p in per_patch),
                   mean_argmax_agreement=float(np.mean([p["argmax_agreement"] for p in per_patch])))
    summary["ok"] = summary["n_ok"] == summary["n_patches"]
    return dict(reference=dict(dir=str(reference), platform_label=mr.get("platform_label"), input_format=mr.get("input_format"),
                               onnxruntime=mr.get("env", {}).get("onnxruntime"), byteorder=mr.get("env", {}).get("byteorder")),
                candidate=dict(dir=str(candidate), platform_label=mc.get("platform_label"), input_format=mc.get("input_format"),
                               onnxruntime=mc.get("env", {}).get("onnxruntime"), byteorder=mc.get("env", {}).get("byteorder")),
                tolerance=dict(max_abs=max_abs, min_agreement=min_agreement),
                model_sha256=mr.get("model_sha256"), inputs_manifest_sha256=mr.get("inputs_manifest_sha256"),
                selection_seed=mr.get("selection_seed"), only_in_reference=sorted(set(ir) - set(ic)),
                only_in_candidate=sorted(set(ic) - set(ir)), summary=summary, per_patch=per_patch)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--max-abs", type=float, default=1e-2, help="dozvoljena max apsolutna razlika logita")
    ap.add_argument("--min-agreement", type=float, default=0.999, help="min udio piksela sa istom klasom")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rep = compare_dirs(a.reference, a.candidate, a.max_abs, a.min_agreement)
    rep["created_utc"] = common.utc_now()
    common.write_json(rep, a.out)
    s = rep["summary"]
    if rep["reference"]["onnxruntime"] != rep["candidate"]["onnxruntime"]:
        print(f"UPOZORENJE: različite verzije onnxruntime: {rep['reference']['onnxruntime']} vs {rep['candidate']['onnxruntime']}")
    print(f"{s['n_ok']}/{s['n_patches']} patcheva u toleranciji; max |Δlogit| = {s['max_abs_diff']:.3g}; "
          f"min slaganje argmax = {s['min_argmax_agreement']:.5f} -> {'OK' if s['ok'] else 'NE PROLAZI'}  ({a.out})")
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
