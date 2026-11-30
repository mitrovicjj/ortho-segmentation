"""Rezultati prva dva v3 treninga na val skupu: tvrde maske naspram svih train maski zaglađenih (σ = 2 px).

Čita samo izlaze notebooka (`outputs/ortho-training-v3*/final/`) i zamrznute skupove; ništa ne trenira, test se ne
čita. Mjeri:
(1) da li per-patch matrice konfuzije ponavljaju brojeve iz notebooka,
(2) razliku zaglađeno − tvrdo za isti seed (mIoU, IoU po klasi, BF1), uz bootstrap interval po jedinicama podjele,
    i istu mjeru za razliku dva seed-a kao referencu za šum,
(3) koliko se predikcije uopšte razlikuju (donja granica broja promijenjenih piksela) i koliko su blizu krive treninga,
(4) koliko zaglađivanje σ = 2 px stvarno mijenja train ciljeve,
(5) mIoU po jedinici podjele,
(6) kontekst za poređenje sa v2: IoU po klasi i odakle dolaze v3 val patchevi u v2 podjeli.

    python -m analysis.v3_val_results
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from analysis.common import RESULTS, ROOT, SEEDS, V2, iou, r, save_result
from src.data.smooth import gaussian_soft_mask

V3 = ROOT / "outputs" / "dataset_v3"
RUNS = {"hard": ROOT / "outputs" / "ortho-training-v3" / "final",
        "smooth": ROOT / "outputs" / "ortho-training-v3-smooth-all" / "final"}
CLASSES = ["background", "building", "road", "water"]
TOLS = [1, 2, 3, 5, 9]                     # mreža tolerancija iz notebooka (redoslijed u `bf`)
SIGMA, N_BOOT, BOOT_SEED = 2.0, 2000, 0


def miou(cm):
    return float(np.nanmean(iou(cm)))


def bf1(cnt):
    # cnt: (..., 4) = [upareni_pred, ukupno_pred, upareni_gt, ukupno_gt], isto kao f1_from_counts u notebooku
    mp, tp_, mg, tg = (cnt[..., k].astype(float) for k in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        prec, rec = np.where(tp_ > 0, mp / tp_, np.nan), np.where(tg > 0, mg / tg, np.nan)
        return np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), np.where((tp_ > 0) & (tg > 0), 0.0, np.nan))


def resamples(clusters, n_boot, rng):
    # isto kao cluster_resamples u notebooku: jedinice podjele se izvlače sa ponavljanjem
    uniq = np.unique(clusters)
    members = {u: np.nonzero(clusters == u)[0] for u in uniq}
    for _ in range(n_boot):
        yield np.concatenate([members[u] for u in rng.choice(uniq, len(uniq))])


def ci(vals):
    return r(np.nanpercentile(np.asarray(vals, float), [2.5, 97.5]))


def metrics(cm_pp, bf_pp, idx=slice(None)):
    cm, bf = cm_pp[idx].sum(0), bf_pp[idx].sum(0)
    f = bf1(bf)                                                   # (tolerancija, klasa)
    return dict(miou=miou(cm), iou=iou(cm), bf1_mean={t: float(np.nanmean(f[i])) for i, t in enumerate(TOLS)},
                bf1=f)


def paired(a, b, clusters, rng):
    """Razlika b − a na istim patchevima; bootstrap izvlači iste jedinice za oba modela."""
    ma, mb = metrics(*a), metrics(*b)
    d_miou, d_iou, d_bf3, d_bf9 = [], [], [], []
    for idx in resamples(clusters, N_BOOT, rng):
        xa, xb = metrics(*a, idx), metrics(*b, idx)
        d_miou.append(xb["miou"] - xa["miou"]); d_iou.append(xb["iou"] - xa["iou"])
        d_bf3.append(xb["bf1_mean"][3] - xa["bf1_mean"][3]); d_bf9.append(xb["bf1_mean"][9] - xa["bf1_mean"][9])
    d_iou = np.array(d_iou)
    changed = np.abs(b[0] - a[0]).sum((1, 2)) // 2                # donja granica: piksela čija se predikcija promijenila
    n_valid = a[0].sum((1, 2))
    return dict(
        delta_miou=r(mb["miou"] - ma["miou"], 5), delta_miou_ci=r(np.percentile(d_miou, [2.5, 97.5]), 5),
        delta_iou={c: r(mb["iou"][k] - ma["iou"][k], 5) for k, c in enumerate(CLASSES)},
        delta_iou_ci={c: r(np.nanpercentile(d_iou[:, k], [2.5, 97.5]), 5) for k, c in enumerate(CLASSES)},
        delta_bf1_mean={str(t): r(mb["bf1_mean"][t] - ma["bf1_mean"][t], 5) for t in TOLS},
        delta_bf1_mean_3px_ci=r(np.percentile(d_bf3, [2.5, 97.5]), 5), delta_bf1_mean_9px_ci=r(np.percentile(d_bf9, [2.5, 97.5]), 5),
        patches_with_identical_confusion=int((changed == 0).sum()),
        changed_pixels_lower_bound_pct=r(100 * changed.sum() / n_valid.sum(), 3))


def curves(log_a, log_b):
    m = min(len(log_a), len(log_b))
    a, b = log_a.iloc[:m], log_b.iloc[:m]
    return dict(epochs_compared=m,
                max_abs_delta_val_miou=r((a.val_miou - b.val_miou).abs().max(), 5),
                mean_abs_delta_val_miou=r((a.val_miou - b.val_miou).abs().mean(), 5),
                max_abs_delta_train_loss=r((a.train_loss - b.train_loss).abs().max(), 5),
                max_abs_delta_train_bce=r((a.train_bce - b.train_bce).abs().max(), 5))


def smoothing_extent(train):
    """Koliko σ = 2 px mijenja train cilj: ista funkcija kao u notebooku i u src/data/smooth.py."""
    n_valid = changed99 = changed50 = argmax_changed = 0
    moved = 0.0
    for row in tqdm(train.itertuples(), total=len(train), desc="zaglađivanje train maski"):
        m = np.load(V3 / row.mask_file)
        valid = m != 255
        soft = gaussian_soft_mask(m, SIGMA, len(CLASSES))
        top = soft.max(0)[valid]
        own = np.take_along_axis(soft, np.where(valid, m, 0)[None].astype(np.int64), 0)[0][valid]   # vjerovatnoća OSM klase
        n_valid += int(valid.sum())
        changed99 += int((top < 0.99).sum())
        changed50 += int((own < 0.5).sum())
        argmax_changed += int((soft.argmax(0)[valid] != m[valid]).sum())
        moved += float((1.0 - own).sum())                         # masa cilja pomjerena sa OSM klase na druge klase
    return dict(train_patches=len(train), valid_pixels=n_valid,
                pixels_target_changed_pct=r(100 * changed99 / n_valid, 3),
                pixels_osm_class_below_half_pct=r(100 * changed50 / n_valid, 3),
                pixels_argmax_changed_pct=r(100 * argmax_changed / n_valid, 3),
                target_mass_moved_pct=r(100 * moved / n_valid, 3))


def main():
    p3 = pd.read_csv(V3 / "patches.csv", dtype={"patch_id": str})
    val = p3[p3.split == "val"].reset_index(drop=True)
    clusters = val.split_unit.to_numpy()
    inputs, res = [V3 / "patches.csv", V2 / "patches.csv", RESULTS / "v2_val_errors.json"], {}

    # (1) per-patch podaci, poravnati po patch_id; provjera da ponavljaju notebook
    data, logs, check = {}, {}, {}
    for run, root in RUNS.items():
        for seed in SEEDS:
            d = root / f"seed{seed}"
            z = np.load(d / "val_per_patch.npz", allow_pickle=True)          # patch_id je niz stringova iz notebooka
            order = pd.Series(np.arange(len(z["patch_id"])), index=z["patch_id"].astype(str))
            assert set(order.index) == set(val.patch_id), f"{run} seed {seed}: drugi val patchevi"
            ix = order.loc[val.patch_id].to_numpy()
            data[run, seed] = (z["cm"][ix].astype(np.int64), z["bf"][ix].astype(np.int64))
            logs[run, seed] = pd.read_csv(d / "train_log.csv")
            saved = json.loads((d / "val_results.json").read_text(encoding="utf-8"))["summary"]
            m = metrics(*data[run, seed])
            assert abs(m["miou"] - saved["miou"]) < 1e-9, f"{run} seed {seed}: mIoU se ne ponavlja"
            cm_all = data[run, seed][0].sum(0)
            check[f"{run}/seed{seed}"] = dict(miou=r(m["miou"], 5), saved=r(saved["miou"], 5),
                                              iou={c: r(m["iou"][k]) for k, c in enumerate(CLASSES)},
                                              predicted_over_osm_area={c: r(cm_all[:, k].sum() / cm_all[k].sum(), 3)
                                                                       for k, c in enumerate(CLASSES)},
                                              bf1_mean={str(t): r(v) for t, v in m["bf1_mean"].items()})
            inputs += [d / "val_per_patch.npz", d / "train_log.csv", d / "val_results.json", d / "train_done.json"]
    res["val_patches"], res["val_split_units"] = len(val), int(len(np.unique(clusters)))
    res["recomputed_from_per_patch"] = check

    # (2) i (3) zaglađeno − tvrdo za isti seed; razlika seed-ova kao referenca
    rng = np.random.default_rng(BOOT_SEED)
    res["smooth_minus_hard"] = {f"seed{s}": paired(data["hard", s], data["smooth", s], clusters, rng) for s in SEEDS}
    res["seed123_minus_seed42_reference"] = {run: paired(data[run, "42"], data[run, "123"], clusters, rng) for run in RUNS}
    res["training_curves"] = {
        **{f"smooth_vs_hard_seed{s}": curves(logs["hard", s], logs["smooth", s]) for s in SEEDS},
        **{f"seed42_vs_seed123_{run}": curves(logs[run, "42"], logs[run, "123"]) for run in RUNS}}
    res["training_runs"] = {f"{run}/seed{s}": dict(**{k: json.loads((RUNS[run] / f"seed{s}" / "train_done.json").read_text(encoding="utf-8"))[k]
                                                      for k in ("best_epoch", "stopped_epoch")},
                                                   seconds_per_epoch=r(logs[run, s].seconds.mean(), 1))
                            for run in RUNS for s in SEEDS}

    # (4) obim zaglađivanja na train skupu
    res["smoothing_extent_train"] = smoothing_extent(p3[p3.split == "train"])

    # (5) po jedinici podjele (tvrde maske)
    per_unit = {}
    for u, g in val.groupby("split_unit"):
        ix = g.index.to_numpy()
        cm42 = data["hard", "42"][0][ix].sum(0)
        per_unit[u] = dict(patches=len(ix), homogeneous=int(g.qc_homogeneous.sum()),
                           class_share_pct={c: r(100 * cm42[k].sum() / cm42.sum(), 1) for k, c in enumerate(CLASSES)},
                           iou_seed42={c: r(v) for c, v in zip(CLASSES, iou(cm42))},
                           **{f"miou_seed{s}": r(miou(data["hard", s][0][ix].sum(0))) for s in SEEDS})
    res["hard_miou_per_split_unit"] = per_unit

    # (6) kontekst za v2: IoU po klasi (v2 model, klase spojene poslije predikcije, v2 val) i porijeklo v3 val patcheva
    v2e = json.loads((RESULTS / "v2_val_errors.json").read_text(encoding="utf-8"))["results"]["seeds"]
    v2m = {s: v2e[s]["merged_background_vegetation"] for s in SEEDS}
    res["v2_reference_merged_on_v2_val"] = {
        f"seed{s}": dict(miou=v2m[s]["miou"], iou=v2m[s]["iou"],
                         miou_without_water=r(np.mean([v for k, v in v2m[s]["iou"].items() if k != "water"])))
        for s in SEEDS}
    p2 = pd.read_csv(V2 / "patches.csv", dtype={"patch_id": str}).set_index("patch_id").split
    v3_split = p3.set_index("patch_id").split
    res["v3_val_patches_by_v2_split"] = {k: int(v) for k, v in p2.loc[val.patch_id].value_counts().items()}
    never_trained = p3.patch_id[p3.split.isin(["val", "buffer"]).to_numpy() & p2.loc[p3.patch_id].isin(["val", "buffer"]).to_numpy()]
    res["patches_never_in_train_or_test_of_either"] = dict(
        total=int(len(never_trained)),
        by_v3_split={k: int(v) for k, v in v3_split.loc[never_trained].value_counts().items()},
        by_v2_split={k: int(v) for k, v in p2.loc[never_trained].value_counts().items()})

    save_result("v3_val_results", res, __file__, inputs, seed=BOOT_SEED)


if __name__ == "__main__":
    main()
