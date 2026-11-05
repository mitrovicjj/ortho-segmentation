"""Pokreće model nad svim pripremljenim ulazima i snima izlaze za poređenje platformi.

Izlazi se UVIJEK snimaju u little-endian redoslijedu (eksplicitno), bez obzira na mašinu, pa se
izlazi sa SPARC-a i sa x86 mogu direktno porediti:
  <patch_id>.logits.npy   float32 '<f4', oblik [1, 5, 640, 640]
  <patch_id>.pred.npy     uint8, argmax po kanalima, oblik [640, 640]

Format ulaza:
  npy        .npy + eksplicitna konverzija u nativni redoslijed (ispravno)
  raw        sirovi bajtovi + eksplicitna konverzija (ispravno)
  raw-naive  sirovi bajtovi tumačeni kao nativni, BEZ konverzije (namjerna greška za demonstraciju:
             na SPARC-u daje besmislene maske)

Upotreba:
  python -m zadatak_b.infer --platform-label x86 --out zadatak_b/results/outputs_x86
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import common, endian
from .bench import make_session

OUT_ORDER = "little"


def run(model, inputs_dir, out_dir, input_format="npy", threads=1, limit=None, platform_label="", onnx_report=None):
    out_dir = Path(out_dir)
    if (out_dir / common.OUTPUTS_MANIFEST).exists():
        raise SystemExit(f"{out_dir} već sadrži izlaze; izaberi drugi --out ili ručno obriši folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    minfo = common.model_info(model, onnx_report)
    manifest, manifest_sha = common.load_inputs_manifest(inputs_dir)
    sess = make_session(model, threads, spin=False)
    name = sess.get_inputs()[0].name
    items = []
    for it in manifest["items"][: limit or None]:
        x = common.load_input(inputs_dir, it, input_format)
        t = time.perf_counter()
        logits = sess.run(None, {name: x})[0]
        dt = time.perf_counter() - t
        if logits.ndim != 4:
            raise ValueError(f"očekivani logiti [N, C, H, W], dobijeno {logits.shape}")
        pred = logits[0].argmax(axis=0).astype(np.uint8)
        lf, pf = f"{it['patch_id']}.logits.npy", f"{it['patch_id']}.pred.npy"
        np.save(out_dir / lf, endian.to_order(logits, OUT_ORDER), allow_pickle=False)
        np.save(out_dir / pf, pred, allow_pickle=False)
        items.append(dict(patch_id=it["patch_id"], logits=lf, logits_sha256=common.sha256_file(out_dir / lf),
                          pred=pf, pred_sha256=common.sha256_file(out_dir / pf), seconds=dt,
                          input_min=float(x.min()), input_max=float(x.max()), finite=bool(np.isfinite(logits).all())))
        print(f"{it['patch_id']}: {dt:.2f} s  ulaz [{x.min():.3g}, {x.max():.3g}]", flush=True)
    common.write_json(dict(platform_label=platform_label, input_format=input_format, threads=threads,
                           output_byteorder=OUT_ORDER, inputs_manifest_sha256=manifest_sha,
                           selection_seed=manifest.get("selection_seed"), crs=manifest.get("crs"), **minfo,
                           items=items, env=common.env_info()), out_dir / common.OUTPUTS_MANIFEST)
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("zadatak_b/data/model_b1.onnx"))
    ap.add_argument("--onnx-report", type=Path, help="onnx_report.json iz notebooka (provjera hasha modela)")
    ap.add_argument("--inputs", type=Path, default=Path("zadatak_b/data/inputs"))
    ap.add_argument("--input-format", choices=common.INPUT_FORMATS, default="npy")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="samo prvih K ulaza")
    ap.add_argument("--platform-label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    items = run(a.model, a.inputs, a.out, a.input_format, a.threads, a.limit, a.platform_label, a.onnx_report)
    print(f"{len(items)} izlaza -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
