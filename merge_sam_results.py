"""
merge_sam_results.py  (RUN LOCALLY, after downloading results_iou.csv from Colab)

v2 - fixed aggregation bug: using min() per patch was statistically guaranteed to
flag most patches as "exclude" simply because patches average ~5.7 buildings each,
and each building has an independent chance of a poor SAM2 match. With min(), the
probability of at least one bad building per patch compounds fast (~55% patches
flagged, matching the ~50% exclude rate seen in v1) even though per-building IoU
is mostly reasonable (median 0.46).

New logic:
- median IoU per patch drives the smooth/exclude/keep decision (robust to one
  outlier building, reflects the overall state of the patch)
- any building with IoU == 0.0 (SAM2 found nothing matching at all) is flagged
  separately for mandatory manual review, regardless of the patch's median,
  since that is the strongest available signal for a true temporal mismatch

Usage:
    python merge_sam_results.py
"""
from pathlib import Path
import pandas as pd

RESULTS_CSV = Path("results_iou.csv")
OUT_CSV = Path("data/patches/problematic_patches_auto.csv")

EXCLUDE_THRESHOLD = 0.15   # patch median below this -> widespread mismatch -> exclude
SMOOTH_THRESHOLD = 0.6     # patch median between exclude and this -> boundary offset -> smooth
                           # patch median above this -> keep
ZERO_IOU_FLAG = 0.0        # any building this low gets flagged for manual review regardless


def classify(median_iou: float):
    if median_iou < EXCLUDE_THRESHOLD:
        return "sam_osm_mismatch_median", "exclude"
    elif median_iou < SMOOTH_THRESHOLD:
        return "sam_osm_boundary_offset", "smooth"
    else:
        return "", "keep"


def main():
    res = pd.read_csv(RESULTS_CSV, dtype={"patch_id": str})

    per_patch = res.groupby("patch_id")["sam_osm_iou"].agg(
        median_sam_osm_iou="median",
        n_buildings="count",
    ).reset_index()

    zero_iou_counts = (
        res[res["sam_osm_iou"] <= ZERO_IOU_FLAG]
        .groupby("patch_id")
        .size()
        .rename("n_zero_iou_buildings")
    )
    per_patch = per_patch.merge(zero_iou_counts, on="patch_id", how="left")
    per_patch["n_zero_iou_buildings"] = per_patch["n_zero_iou_buildings"].fillna(0).astype(int)

    classified = per_patch["median_sam_osm_iou"].apply(lambda v: pd.Series(classify(v)))
    classified.columns = ["reason", "action"]
    per_patch = pd.concat([per_patch, classified], axis=1)

    # override: any patch with a zero-IoU building gets flagged for manual review
    # even if its median looks fine, since this is the strongest individual signal
    has_zero = per_patch["n_zero_iou_buildings"] > 0
    per_patch.loc[has_zero & (per_patch["action"] == "keep"), "action"] = "review"
    per_patch.loc[has_zero & (per_patch["action"] == "review"), "reason"] = "contains_zero_iou_building"

    print(f"Total patches scored: {len(per_patch)}")
    print(per_patch["action"].value_counts())
    print(f"\nPatches containing at least one zero-IoU building: {has_zero.sum()}")
    print("These are the strongest candidates for genuine temporal mismatch (case 1).")

    per_patch.to_csv(OUT_CSV, index=False)
    print(f"\n[OK] {OUT_CSV}")
    print("Merge this with your manually reviewed problematic_patches.csv before running create_final_dataset.py.")


if __name__ == "__main__":
    main()