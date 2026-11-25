"""Korak smooth: zaglađivanje oznaka (Gauss, σ = 2 px) u zonama intenzivne izgradnje.

Tvrda maska se uvijek čuva, a val i test se nikad ne zaglađuju. Kad je `SMOOTHING` isključen (v3), korak samo
provjerava da soft maske ne postoje i da su tvrde maske iste kao pri podjeli.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from tqdm import tqdm

from src.config import IGNORE
from src.data import plots
from src.data.split import SPLIT_NAMES, split_mask_hash


def gaussian_soft_mask(mask, sigma, n_classes):
    # one-hot po klasi, Gauss, pa renormalizacija po pikselu; ignore pikseli su nul-vektor
    valid = mask != IGNORE
    soft = np.zeros((n_classes, *mask.shape), np.float32)
    for c_ in range(n_classes):
        soft[c_] = ndi.gaussian_filter(((mask == c_) & valid).astype(np.float32), sigma, mode="nearest")
    s_ = soft.sum(axis=0)
    soft[:, valid] /= s_[valid]
    soft[:, ~valid] = 0.0
    return soft


def _run_disabled(ctx, Q, is_train, soft_dir, masks):
    # zaglađivanje isključeno (v3): kolone ostaju radi istog formata tabele, ali nijedan patch nema soft masku
    Q["smooth_zone"] = False
    Q["label_type"] = "hard"
    Q["soft_mask_file"] = ""
    if soft_dir.exists():
        for f_ in soft_dir.glob("*.npy"):
            f_.unlink()
    assert not soft_dir.exists() or not any(soft_dir.glob("*.npy")), "soft maske ne smiju postojati kad je zaglađivanje isključeno"
    for s_ in SPLIT_NAMES:
        assert split_mask_hash(Q, s_, masks) == ctx.mask_hash_at_split[s_], "tvrde maske su promijenjene"
    ctx.manifest.data["derived"]["smoothing"] = {"enabled": False, "sigma_px": None, "n_smoothed": 0, "n_train": int(is_train.sum())}
    ctx.manifest.save()


def run(ctx):
    cfg, Q, is_train, soft_dir, masks = ctx.cfg, ctx.Q, ctx.is_train, ctx.dirs["masks_soft"], ctx.dirs["masks"]
    if not cfg.SMOOTHING:
        _run_disabled(ctx, Q, is_train, soft_dir, masks)
        return

    # zone
    tb = Q[is_train & Q.has_buildings & Q.evid_ratio.notna()]
    dense_thr = float(np.percentile(tb.building_share, cfg.SMOOTH_DENSE_PCTL))
    unc_thr = float(np.percentile(tb.evid_ratio, cfg.SMOOTH_UNCERTAIN_PCTL))
    uncertain = Q["evid_ratio"] <= unc_thr
    if ctx.verdicts is not None:
        uncertain = uncertain | Q.patch_id.isin(ctx.verdicts[ctx.verdicts.verdict.isin(["offset", "mismatch"])].patch_id)
    Q["smooth_zone"] = is_train & Q.has_buildings & (Q.building_share >= dense_thr) & uncertain
    Q["label_type"] = np.where(Q.smooth_zone, "smoothed", "hard")

    # generisanje
    Q["soft_mask_file"] = ""
    for f_ in soft_dir.glob("*.npy"):        # soft maske iz ranijeg izvršavanja izvedene su iz maski koje su se mogle promijeniti
        f_.unlink()
    for t in tqdm(Q[Q.smooth_zone].itertuples(index=False), total=int(Q.smooth_zone.sum()), desc="soft maske"):
        soft = gaussian_soft_mask(np.load(masks / f"{t.patch_id}.npy"), cfg.SIGMA_SMOOTH, cfg.N_CLASSES)
        np.save(soft_dir / f"{t.patch_id}.npy", soft.astype(np.float16))
    Q.loc[Q.smooth_zone, "soft_mask_file"] = "masks_soft_sigma2/" + Q.loc[Q.smooth_zone, "patch_id"] + ".npy"

    # provjere
    n_soft = len(list(soft_dir.glob("*.npy")))
    assert n_soft == int(Q.smooth_zone.sum()), "broj soft maski ne odgovara broju zona"
    assert not Q.loc[Q.split.isin(["val", "test", "buffer"]), "smooth_zone"].any(), "val/test/buffer ne smiju biti zaglađeni"
    for pid in Q[Q.smooth_zone].patch_id.head(5):
        hard_ = np.load(masks / f"{pid}.npy")
        soft_ = np.load(soft_dir / f"{pid}.npy").astype(np.float32)
        v_ = hard_ != IGNORE
        assert np.abs(soft_[:, v_].sum(axis=0) - 1.0).max() < 3e-3, "suma soft maske po pikselu nije 1 (float16 tolerancija)"
        assert (soft_[:, ~v_] == 0).all()
    for s_ in SPLIT_NAMES:
        assert split_mask_hash(Q, s_, masks) == ctx.mask_hash_at_split[s_], "tvrde maske su promijenjene"

    plots.smoothing_examples(ctx)
    ctx.manifest.data["derived"]["smoothing"] = {"sigma_px": cfg.SIGMA_SMOOTH, "dense_threshold_building_share": dense_thr, "uncertain_threshold_evid_ratio": unc_thr,
                                                 "n_smoothed": int(Q.smooth_zone.sum()), "n_train": int(is_train.sum())}
    ctx.manifest.save()
