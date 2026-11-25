"""Analiza grešaka v2 modela na val skupu (bez treninga, test se ne čita).

Mjeri: (1) da li CPU ponavlja sačuvani T4 rezultat, (2) mIoU bez QC patcheva, bez vode i po jedinici podjele,
(3) mIoU kad su background i vegetation jedna klasa, (4) koje zamjene klasa čine greške, (5) šta mijenja korekcija
logita za ln(pos_weight), (6) odnos predviđene i OSM površine po klasi, (7) BF1 zgrada na široj mreži tolerancija i
referentnu krivu za čist pomak maske, (8) ExG piksela koje model zove vegetacijom a OSM background.

Treba prvo `python -m analysis.v2_val_logits`. Zatim:

    python -m analysis.v2_val_errors
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from analysis.common import C4, C5, IGNORE, LARGE, SEEDS, TRAIN_V2, V2, confusion, iou, merge_cm, r, save_result

TOLS = [1, 2, 3, 5, 9, 15, 20, 30, 45]           # šira mreža od notebooka (1-9 px), da se vidi gdje BF1 prestaje da raste
SHIFT_SEED, SHIFT_N = 0, 60


def up(lg):
    return F.interpolate(torch.from_numpy(lg)[None], size=(640, 640), mode="bilinear", align_corners=False)[0].numpy()


def exg(rgb):
    x = rgb.astype(np.float32) / 255.0
    s = x.sum(-1) + 1e-6
    return 2 * x[..., 1] / s - x[..., 0] / s - x[..., 2] / s


def boundary(m):
    return m & ~ndi.binary_erosion(m, border_value=1)


def bf_counts(pred, gt, tols):
    # brojači za BF1 po klasi: [pogođene ivice predikcije, sve ivice predikcije, pogođene ivice OSM-a, sve ivice OSM-a]
    valid = gt != IGNORE
    near = ndi.binary_dilation(~valid, iterations=2) if (~valid).any() else None
    out = np.zeros((len(tols), 5, 4), np.int64)
    for c in range(5):
        gb, pb = boundary(gt == c), boundary((pred == c) & valid)
        if near is not None:
            gb &= ~near
            pb &= ~near
        out[:, c, 1], out[:, c, 3] = pb.sum(), gb.sum()
        if pb.sum() == 0 or gb.sum() == 0:
            continue
        dg, dp = ndi.distance_transform_edt(~gb), ndi.distance_transform_edt(~pb)
        for t, tol in enumerate(tols):
            out[t, c, 0], out[t, c, 2] = (dg[pb] <= tol).sum(), (dp[gb] <= tol).sum()
    return out


def f1(cnt):
    mp, tp, mg, tg = (cnt[..., k].astype(float) for k in range(4))
    p, rc = mp / np.maximum(tp, 1), mg / np.maximum(tg, 1)
    return np.where(p + rc > 0, 2 * p * rc / np.maximum(p + rc, 1e-9), 0), p, rc


def miou_block(cms, clean, units):
    tot = cms.sum(0)
    i = iou(tot)
    out = dict(miou=r(np.nanmean(i)), miou_without_qc_patches=r(np.nanmean(iou(cms[clean].sum(0)))),
               iou={c: r(v) for c, v in zip(C5, i)},
               predicted_over_osm_area={c: r(v, 3) for c, v in zip(C5, tot.sum(0) / tot.sum(1))})
    out["miou_per_split_unit"] = {u: dict(patches=int((units == u).sum()), miou=r(np.nanmean(iou(cms[units == u].sum(0)))))
                                  for u in pd.unique(units)}
    return out


def error_shares(cm):
    err = cm.sum() - np.trace(cm)
    pair = lambda a, b: r(100 * (cm[a, b] + cm[b, a]) / err, 1)   # noqa: E731
    bg_any = cm[0].sum() + cm[:, 0].sum() - 2 * cm[0, 0]
    return {"background<->vegetation_pct": pair(0, 2), "background<->road_pct": pair(0, 3), "background<->building_pct": pair(0, 1),
            "errors_involving_background_pct": r(100 * bg_any / err, 1)}


def main():
    patches = pd.read_csv(V2 / "patches.csv", dtype={"patch_id": str})
    val = patches[patches.split == "val"].reset_index(drop=True)
    clean = ~(val.qc_homogeneous.astype(bool) | val.qc_low_evidence.astype(bool)).to_numpy()
    hom = val.qc_homogeneous.astype(bool).to_numpy()
    units = val.split_unit.to_numpy()
    exg_thr = json.loads((V2 / "manifest.json").read_text(encoding="utf-8"))["derived"]["exg_threshold"]["threshold"]
    masks = [np.load(V2 / f) for f in val.mask_file]
    imgs = [np.load(V2 / f) for f in val.image_file]
    res = {"val_patches": len(val), "val_patches_without_qc_flags": int(clean.sum()), "seeds": {}}
    inputs = [V2 / "patches.csv", V2 / "manifest.json"]

    for seed in SEEDS:
        z = np.load(TRAIN_V2 / f"seed{seed}" / "val_per_patch.npz", allow_pickle=True)
        assert list(z["patch_id"]) == list(val.patch_id), "redoslijed val patcheva se ne poklapa"
        saved = z["cm"]
        train_done = json.loads((TRAIN_V2 / f"seed{seed}" / "train_done.json").read_text(encoding="utf-8"))
        lnw = np.log(np.asarray(train_done["pos_weight"], np.float32))
        lg = np.load(LARGE / f"v2_val_logits_seed{seed}.npy")
        inputs += [TRAIN_V2 / f"seed{seed}" / "val_per_patch.npz", TRAIN_V2 / f"seed{seed}" / "train_done.json", LARGE / f"v2_val_logits_seed{seed}.npy"]

        cms = {"bez_korekcije": [], "korekcija_0.5_ln_w": [], "korekcija_ln_w": []}
        bf = {"bez_korekcije": np.zeros((len(TOLS), 5, 4), np.int64), "korekcija_ln_w": np.zeros((len(TOLS), 5, 4), np.int64)}
        green = []
        for k in range(len(val)):
            L, gt = up(lg[k]), masks[k]
            preds = {"bez_korekcije": L.argmax(0), "korekcija_0.5_ln_w": (L - 0.5 * lnw[:, None, None]).argmax(0),
                     "korekcija_ln_w": (L - lnw[:, None, None]).argmax(0)}
            for name, p in preds.items():
                cms[name].append(confusion(p.astype(np.uint8), gt))
            m = (gt == 0) & (preds["bez_korekcije"] == 2)
            if m.any():
                green.append(exg(imgs[k])[m][::37])
            if seed == "42":
                for name in bf:
                    bf[name] += bf_counts(preds[name].astype(np.uint8), gt, TOLS)
        cms = {k: np.stack(v) for k, v in cms.items()}
        a = cms["bez_korekcije"]
        green = np.concatenate(green)

        s = res["seeds"][seed] = {}
        s["cpu_vs_saved_t4"] = dict(miou_cpu=r(np.nanmean(iou(a.sum(0))), 6), miou_saved=r(np.nanmean(iou(saved.sum(0))), 6),
                                    pixels_different_pct=r(100 * np.abs(a - saved).sum() / 2 / a.sum(), 3))
        s["saved"] = miou_block(saved, clean, units)
        s["saved"]["miou_without_water"] = r(np.nanmean(iou(saved.sum(0))[:4]))
        merged = merge_cm(saved.sum(0))
        s["merged_background_vegetation"] = dict(iou={c: r(v) for c, v in zip(C4, iou(merged))}, miou=r(np.nanmean(iou(merged))))
        s["error_shares"] = error_shares(saved.sum(0))
        s["vegetation_recall_by_group"] = {
            name: dict(osm_vegetation_mpx=r(saved[g].sum(0)[2].sum() / 1e6, 2), correct_pct=r(100 * saved[g].sum(0)[2, 2] / saved[g].sum(0)[2].sum(), 1),
                       to_background_pct=r(100 * saved[g].sum(0)[2, 0] / saved[g].sum(0)[2].sum(), 1))
            for name, g in (("homogeni", hom), ("ostali", ~hom))}
        s["pos_weight"] = r(np.exp(lnw), 3)
        s["logit_correction"] = {name: miou_block(c, clean, units) for name, c in cms.items()}
        s["osm_background_predicted_vegetation_exg"] = dict(n_sampled=int(len(green)), exg_threshold=r(exg_thr),
                                                             share_above_threshold_pct=r(100 * (green > exg_thr).mean(), 1),
                                                             p10_p50_p90=r(np.percentile(green, [10, 50, 90]), 3))
        if seed == "42":
            s["bf1_building_wide_grid"] = {"tolerance_px": TOLS}
            for name, cnt in bf.items():
                fv, p, rc = f1(cnt)
                s["bf1_building_wide_grid"][name] = dict(f1=r(fv[:, 1], 3), precision=r(p[:, 1], 3), recall=r(rc[:, 1], 3))

    # referentna kriva: OSM maska naspram iste maske pomaknute za k px (koliko BF1 pada samo zbog pomaka)
    rng = np.random.default_rng(SHIFT_SEED)
    sel = rng.permutation(len(val))[:SHIFT_N]
    ref = {}
    for shift in (0, 5, 10, 16, 25):
        cnt = np.zeros((len(TOLS), 5, 4), np.int64)
        dy, dx = int(round(shift * 0.5)), int(round(shift * 0.87))
        for k in sel:
            gt = masks[k]
            sh = np.roll(np.roll(gt, dy, 0), dx, 1)
            sh[:dy, :] = 0
            sh[:, :dx] = 0
            sh = np.where(sh == IGNORE, 0, sh).astype(np.uint8)
            cnt += bf_counts(sh, gt, TOLS)
        ref[str(shift)] = r(f1(cnt)[0][:, 1], 3)
    res["bf1_building_reference_pure_shift"] = {"tolerance_px": TOLS, "patches": SHIFT_N, "f1_by_shift_px": ref}

    for seed in SEEDS:
        s = res["seeds"][seed]
        print(f"seed {seed}: CPU {s['cpu_vs_saved_t4']}, mIoU {s['saved']['miou']}, bez QC {s['saved']['miou_without_qc_patches']}, "
              f"bez vode {s['saved']['miou_without_water']}, spojeno {s['merged_background_vegetation']}, greške {s['error_shares']}")
        print("   korekcija:", {k: (v["miou"], v["iou"]["background"]) for k, v in s["logit_correction"].items()},
              "| površina:", s["saved"]["predicted_over_osm_area"])
        print("   po jedinici:", s["saved"]["miou_per_split_unit"])
    print("BF1 zgrade (seed 42):", res["seeds"]["42"]["bf1_building_wide_grid"]["bez_korekcije"]["f1"])
    print("referentni pomak:", ref)
    save_result("v2_val_errors", res, __file__, inputs, seed=SHIFT_SEED)


if __name__ == "__main__":
    main()
