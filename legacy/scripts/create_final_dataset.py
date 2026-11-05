"""
create_final_dataset.py

Builds dataset_final.csv from dataset.csv + problematic_patches_manual.csv
(your visually reviewed, final QC decisions) and the sigma=2 soft masks
produced by label_smoothing.ipynb.

Rules:
  - action == "exclude"            -> dropped entirely (both train/val)
  - action == "smooth" & train     -> kept, label_type = "smoothed",
                                       mask_file points to labels_smoothed/sigma_2/
  - action == "smooth" & val       -> kept, label_type = "hard" (NOT smoothed and
                                       NOT dropped). Smoothing is a training-time
                                       tolerance mechanism; validation must stay on
                                       real, unmodified OSM labels to measure genuine
                                       performance. Since "smooth" is only ever assigned to
                                       patches containing buildings, dropping them
                                       selectively starves the val set of building
                                       pixels and distorts its class balance.
  - action == "keep" / not listed  -> kept as-is, label_type = "hard"

Prints progress and warnings at every step so errors are easy to spot.

Usage:
    python create_final_dataset.py
"""
from pathlib import Path
import sys
import pandas as pd

DATA_DIR = Path("data")
PATCHES_DIR = DATA_DIR / "patches"

DATASET_CSV = PATCHES_DIR / "dataset.csv"
PROBLEMATIC_CSV = PATCHES_DIR / "problematic_patches_manual.csv"
OUT_CSV = PATCHES_DIR / "dataset_final.csv"

SOFT_MASKS_DIR = Path("data/labels_smoothed/sigma_2")

PATCH_SIZE = 640
CLASS_NAMES = {0: "background", 1: "building", 2: "vegetation", 3: "road", 4: "water"}
CLASS_PIXEL_COLS = [f"{name}_pixels" for name in CLASS_NAMES.values()]

VALID_ACTIONS = {"keep", "smooth", "exclude"}


def step(msg):
    print(f"\n>>> {msg}")


def print_class_balance(df: pd.DataFrame, label: str):
    if df.empty:
        print(f"{label}: (empty, skipping)")
        return
    total_pixels = len(df) * PATCH_SIZE * PATCH_SIZE
    print(f"\n{label} ({len(df):,} patches)")
    for col in CLASS_PIXEL_COLS:
        pixels = int(df[col].sum())
        pct = pixels / total_pixels * 100
        print(f"  {col.replace('_pixels', ''):12s}: {pixels:>12,} px ({pct:6.2f}%)")


def main():
    print("=" * 80)
    print("FINAL DATASET ASSEMBLY")
    print("=" * 80)

    step("Checking input files...")
    for path in [DATASET_CSV, PROBLEMATIC_CSV]:
        if not path.exists():
            print(f"  [ERROR] missing file: {path}")
            sys.exit(1)
        print(f"  [OK] found: {path}")

    step(f"Loading {DATASET_CSV}")
    df = pd.read_csv(DATASET_CSV, dtype={"patch_id": str})
    print(f"  loaded {len(df)} rows, {df['patch_id'].nunique()} unique patch_id")
    missing_cols = {"patch_id", "split", "mask_file"} - set(df.columns)
    if missing_cols:
        print(f"  [ERROR] dataset.csv is missing expected columns: {missing_cols}")
        sys.exit(1)

    step(f"Loading {PROBLEMATIC_CSV}")
    prob = pd.read_csv(PROBLEMATIC_CSV, dtype={"patch_id": str})
    print(f"  loaded {len(prob)} rows")
    prob["patch_id"] = prob["patch_id"].str.zfill(5)
    print("  applied zfill(5) to patch_id to restore any lost leading zeros")

    bad_actions = set(prob["action"].dropna().unique()) - VALID_ACTIONS
    if bad_actions:
        print(f"  [WARNING] found unexpected action values, treated as 'keep' during merge: {bad_actions}")
        print(f"  [WARNING] resolve these manually in {PROBLEMATIC_CSV.name} before treating this dataset as final")

    dup_ids = prob[prob.duplicated("patch_id", keep=False)]["patch_id"].unique()
    if len(dup_ids) > 0:
        print(f"  [WARNING] {len(dup_ids)} patch_id appear more than once in {PROBLEMATIC_CSV.name} "
              f"(last occurrence will win in the merge): {list(dup_ids)[:10]}{'...' if len(dup_ids) > 10 else ''}")

    step("Merging dataset.csv with problematic_patches_manual.csv")
    before = len(df)
    df = df.merge(prob[["patch_id", "reason", "action"]].drop_duplicates("patch_id", keep="last"),
                  on="patch_id", how="left")
    if len(df) != before:
        print(f"  [ERROR] row count changed after merge ({before} -> {len(df)}), check for duplicate patch_id in dataset.csv")
        sys.exit(1)
    df["action"] = df["action"].fillna("keep")
    print(f"  merge OK, {len(df)} rows")
    print("  action distribution after merge:")
    print(df["action"].value_counts().to_string())

    n_total = len(df)

    step("Applying 'exclude' rule (removed from both splits)")
    excluded = df[df["action"] == "exclude"].copy()
    df = df[df["action"] != "exclude"].copy()
    print(f"  removed {len(excluded)} patches, {len(df)} remain")
    excl_by_split = excluded["split"].value_counts().to_dict()
    print(f"  excluded breakdown by split: {excl_by_split}")

    step("Assigning label_type")
    df["label_type"] = "hard"
    smooth_train_mask = (df["action"] == "smooth") & (df["split"] == "train")
    smooth_val_mask = (df["action"] == "smooth") & (df["split"] == "val")
    df.loc[smooth_train_mask, "label_type"] = "smoothed"
    print(f"  {smooth_train_mask.sum()} train patches marked as 'smoothed'")
    print(f"  {smooth_val_mask.sum()} val patches flagged 'smooth' -> KEPT with hard mask "
          f"(not smoothed, not dropped; see chapter_final_dataset.tex for rationale)")

    step("Pointing smoothed train patches to sigma_2 masks")
    missing_soft_masks = []
    for pid in df.loc[smooth_train_mask, "patch_id"]:
        soft_path = SOFT_MASKS_DIR / f"patch_{pid}.npy"
        if not soft_path.exists():
            missing_soft_masks.append(pid)

    if missing_soft_masks:
        print(f"  [WARNING] {len(missing_soft_masks)} smoothed patches have NO corresponding .npy file in "
              f"{SOFT_MASKS_DIR} (did you run label_smoothing.ipynb for all of them?)")
        print(f"    missing example patch_id(s): {missing_soft_masks[:10]}{'...' if len(missing_soft_masks) > 10 else ''}")
    else:
        print(f"  [OK] all smoothed patches have a matching .npy file in {SOFT_MASKS_DIR}")

    df.loc[smooth_train_mask, "mask_file"] = df.loc[smooth_train_mask, "patch_id"].apply(
        lambda pid: f"{SOFT_MASKS_DIR.as_posix()}/patch_{pid}.npy"
    )

    df["use_for_training"] = True

    step(f"Saving {OUT_CSV}")
    df.to_csv(OUT_CSV, index=False)
    print(f"  [OK] saved {len(df)} rows")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Original patches:                 {n_total}")
    print(f"Excluded (temporal mismatch etc):  {len(excluded)}  (by split: {excl_by_split})")
    print(f"Final patches:                     {len(df)}")
    if missing_soft_masks:
        print(f"Smoothed patches missing .npy:     {len(missing_soft_masks)}  <-- FIX BEFORE TRAINING")
    if bad_actions:
        print(f"Unresolved non-standard actions:   {bad_actions}  <-- RESOLVE BEFORE FINALIZING")
    print("\nBy split / label_type:")
    print(df.groupby(["split", "label_type"]).size())

    print_class_balance(df, "CLASS BALANCE - FINAL DATASET")
    print_class_balance(df[df["split"] == "train"], "TRAIN")
    print_class_balance(df[df["split"] == "val"], "VAL")

    print(f"\n[DONE] {OUT_CSV}")


if __name__ == "__main__":
    main()