"""Pregledne slike za val skup v2: ortofoto, OSM maska i predikcija modela (seed 42).

Dvije slike u `outputs/analysis/`: `v2_sheet_urban.png` (8 nasumičnih nehomogenih patcheva iz jedinice
881e1b12a7fffff) i `v2_sheet_bg_veg.png` (8 patcheva gdje model najviše OSM background-a zove vegetacijom).
Treba prvo `python -m analysis.v2_val_logits`. Test skup se ne čita.

    python -m analysis.v2_val_sheets
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from analysis.common import LARGE, TRAIN_V2, V2, r, save_result  # noqa: E402

COL = np.array([(40, 40, 40), (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200)], np.uint8)
URBAN_UNIT, PICK_SEED, PX = "881e1b12a7fffff", 1, 640 * 640


def colour(a):
    out = COL[np.minimum(a, 4)].copy()
    out[a == 255] = (190, 190, 190)
    return out


def main():
    patches = pd.read_csv(V2 / "patches.csv", dtype={"patch_id": str})
    val = patches[patches.split == "val"].reset_index(drop=True)
    hom = val.qc_homogeneous.astype(bool).to_numpy()
    lg = np.load(LARGE / "v2_val_logits_seed42.npy")
    cm = np.load(TRAIN_V2 / "seed42" / "val_per_patch.npz", allow_pickle=True)["cm"]

    def row_for(ax, k):
        img, gt = np.load(V2 / val.image_file[k]), np.load(V2 / val.mask_file[k])
        L = F.interpolate(torch.from_numpy(lg[k])[None], size=(640, 640), mode="bilinear", align_corners=False)[0].numpy()
        for a, data, t in zip(ax, (img, colour(gt), colour(L.argmax(0).astype(np.uint8))), (f"{val.split_unit[k][8:12]} #{k}", "OSM", "model s42")):
            a.imshow(data[::2, ::2])
            a.set_title(t, fontsize=8)
            a.axis("off")

    def sheet(idx, name):
        fig, axes = plt.subplots(4, 6, figsize=(13.5, 9.2))
        for j, k in enumerate(idx):
            row_for(axes[j % 4, (j // 4) * 3:(j // 4) * 3 + 3], k)
        fig.tight_layout(pad=0.3)
        fig.savefig(LARGE / name, dpi=84)
        plt.close(fig)

    bg2veg = cm[:, 0, 2] / PX
    urban = np.nonzero((val.split_unit == URBAN_UNIT).to_numpy() & ~hom)[0]
    sel_urban = np.random.default_rng(PICK_SEED).choice(urban, 8, replace=False)
    sel_bgveg = np.argsort(-bg2veg)[:8]
    sheet(sel_urban, "v2_sheet_urban.png")
    sheet(sel_bgveg, "v2_sheet_bg_veg.png")
    res = {"urban": [val.patch_id[k] for k in sel_urban],
           "bg_veg": [dict(patch_id=val.patch_id[k], osm_background_predicted_vegetation_share=r(bg2veg[k], 3)) for k in sel_bgveg],
           "figures": ["outputs/analysis/v2_sheet_urban.png", "outputs/analysis/v2_sheet_bg_veg.png"]}
    save_result("v2_val_sheets", res, __file__, [V2 / "patches.csv", TRAIN_V2 / "seed42" / "val_per_patch.npz", LARGE / "v2_val_logits_seed42.npy"],
                seed=PICK_SEED)


if __name__ == "__main__":
    main()
