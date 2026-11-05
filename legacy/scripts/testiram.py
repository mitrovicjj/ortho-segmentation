import pandas as pd

res = pd.read_csv("results_iou.csv", dtype={"patch_id": str})

print("Broj zgrada ukupno:", len(res))
print("Broj patcheva:", res["patch_id"].nunique())
print("Prosecan broj zgrada po patchu:", len(res) / res["patch_id"].nunique())
print()
print("Raspodela IoU po ZGRADI (ne po patchu):")
print(res["sam_osm_iou"].describe())
print()
print("Koliko zgrada ima IoU == 0.0 (SAM2 vratio prazno/potpuno pogresno):")
print((res["sam_osm_iou"] == 0.0).sum(), "/", len(res))
print()
print("Koliko patcheva ima SAMO JEDNU zgradu sa lošim IoU, a ostale dobre:")
per_patch = res.groupby("patch_id")["sam_osm_iou"]
n_buildings = per_patch.count()
n_bad = res[res["sam_osm_iou"] < 0.15].groupby("patch_id").size()
frac_bad = (n_bad / n_buildings).fillna(0)
print(frac_bad.describe())