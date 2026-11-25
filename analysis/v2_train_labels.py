"""Train oznake v2: koliko soft maske mijenjaju cilj i koliki dio uzorkovanja otpada na homogene patcheve.

Rezultat je `analysis/results/v2_train_labels.json`. Ne treba model.

    python -m analysis.v2_train_labels
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common import IGNORE, V2, r, save_result

CHANGED = 0.99          # piksel ima "promijenjen cilj" ako je najveća vjerovatnoća u soft maski ispod 0.99


def main():
    P = pd.read_csv(V2 / "patches.csv", dtype={"patch_id": str})
    tr = P[P.split == "train"]
    total_valid = soft_valid = changed = flipped = 0
    for row in tr.itertuples():
        hard = np.load(V2 / row.mask_file)
        valid = hard != IGNORE
        total_valid += int(valid.sum())
        if row.label_type != "smoothed":
            continue
        soft = np.load(V2 / row.soft_mask_file).astype(np.float32)
        soft_valid += int(valid.sum())
        changed += int(((soft.max(0) < CHANGED) & valid).sum())
        flipped += int(((soft.argmax(0) != hard) & valid).sum())

    smoothed = tr[tr.label_type == "smoothed"]
    dec = pd.read_csv(V2 / "cleaning_decisions.csv", dtype={"patch_id": str})
    w = tr.sample_weight.to_numpy(float)
    hom = tr.qc_homogeneous.astype(bool).to_numpy()
    res = {
        "train_patches": len(tr), "smoothed_patches": len(smoothed),
        "valid_train_pixels": total_valid, "pixels_in_smoothed_patches_pct": r(100 * soft_valid / total_valid, 2),
        "target_changed_threshold": CHANGED,
        "target_changed_pct_of_smoothed_patches": r(100 * changed / soft_valid, 2),
        "target_changed_pct_of_all_train_pixels": r(100 * changed / total_valid, 2),
        "argmax_changed_pixels": flipped,
        "smoothed_patches_with_a_cleaning_decision_row": int(smoothed.patch_id.isin(dec.patch_id).sum()),
        "cleaning_decision_reasons": dec.groupby(["decision", "reason"]).size().rename("rows").reset_index().to_dict(orient="records"),
        "homogeneous_train_patches": int(hom.sum()), "homogeneous_weight": r(w[hom].mean() if hom.any() else np.nan, 3),
        "homogeneous_share_of_sampling_pct": r(100 * w[hom].sum() / w.sum(), 1),
    }
    print(res)
    save_result("v2_train_labels", res, __file__, [V2 / "patches.csv", V2 / "cleaning_decisions.csv"])


if __name__ == "__main__":
    main()
