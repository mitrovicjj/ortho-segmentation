"""Korak report: konačne tabele, ponovna provjera curenja, grupe za pregled, kartica skupa i hash izlaza."""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import windows as rwin
from rasterio.windows import Window
from shapely.geometry import box

from src.data import plots
from src.data.split import SPLIT_NAMES, leakage_checks, split_mask_hash
from src.provenance import sha256_dir, sha256_file, write_json

BIG_DIRS = {"images": "*.npy", "masks": "*.npy", "masks_soft_sigma2": "*.npy"}
REQUIREMENTS = [
    ("OSM oznake (zgrade, putevi, voda, vegetacija) preko osmnx/Overpass", "osm", "osm_raw/*.geojson, osm_meta.json"),
    ("Rasterizacija u višeklasne maske (rasterio)", "rasterize, patches", "masks/*.npy"),
    ("CRS greška pri reprojekciji 4326 ↔ ciljni CRS", "ortho, align", "manifest.json (round-trip), alignment/tolerances.json"),
    ("Vizuelna provjera 50 patcheva u QGIS-u (overlay)", "visual", "qgis_visual_check/"),
    ("Canny + prosječna udaljenost ivica zgrada od OSM granice, prag 3 px", "align", "alignment/*.csv|json, figures/05*.png"),
    ("Filtracija: površina < 20 m², elongation > 10", "clean", "layer_filter_log.csv"),
    ("Label smoothing σ = 2 px u zonama intenzivne izgradnje", "smooth", "masks_soft_sigma2/, patches.csv (label_type)"),
    ("Patchevi 640×640", "patches", "images/, masks/, patches.csv"),
    ("Prostorni split po H3 gridu bez curenja", "split, report", "splits.csv, leakage_report.json"),
    ("Reproducibilnost (seed, verzije, CRS, hash)", "svi", "manifest.json, outputs_hashes.csv"),
]


def _final_table(ctx):
    cfg, Q = ctx.cfg, ctx.Q
    Q["image_file"] = "images/" + Q.patch_id + ".npy"
    Q["mask_file"] = "masks/" + Q.patch_id + ".npy"
    Q["use_for_training"] = (Q.split == "train")
    Q["use_for_eval"] = Q.split.isin(["val", "test"])
    final_cols = ["patch_id", "hex_id", "split_unit", "split", "tile_i", "tile_j", "row", "col", "image_file", "mask_file", "soft_mask_file", "label_type",
                  "sample_weight", "use_for_training", "use_for_eval", "nodata_frac", *[f"px_{c}" for c in range(cfg.N_CLASSES)], "px_ignore", "px_ignore_exg",
                  "homogeneity", "dominant_class", "building_share", "evid_obs", "evid_null", "evid_ratio", "qc_homogeneous", "qc_low_evidence",
                  "smooth_zone", "split_before_buffer", "buffer_neighbor_split", "buffer_dist_tiles"]
    patches = Q[final_cols].copy()
    patches.to_csv(ctx.out / "patches.csv", index=False)
    ctx.manifest.register(ctx.out / "patches.csv", "konačna tabela patcheva")
    return patches


def _class_balance(ctx, patches):
    # klasni balans po skupu uz bootstrap interval po H3 ćelijama
    cfg = ctx.cfg
    px_cols = [f"px_{c}" for c in range(cfg.N_CLASSES)]
    rng_c = np.random.default_rng(cfg.SEED + 12)

    def share_ci(df_, n_boot=1000):
        g_ = df_.groupby("hex_id")[px_cols].sum().values.astype(float)
        sh = []
        for _ in range(n_boot):
            s_ = g_[rng_c.integers(0, len(g_), len(g_))].sum(axis=0)
            sh.append(s_ / s_.sum())
        sh = np.array(sh)
        pt = g_.sum(axis=0) / g_.sum()
        return pt, np.percentile(sh, 2.5, axis=0), np.percentile(sh, 97.5, axis=0)

    rows = []
    for s_ in SPLIT_NAMES:
        pt, lo, hi = share_ci(patches[patches.split == s_])
        rows.append({"split": s_, "patcheva": int((patches.split == s_).sum()), "H3 ćelija": int(patches[patches.split == s_].hex_id.nunique()),
                     **{cfg.CLASS_NAMES[c]: f"{100 * pt[c]:.1f} [{100 * lo[c]:.1f}-{100 * hi[c]:.1f}]" for c in range(cfg.N_CLASSES)}})
    return pd.DataFrame(rows)


def _pct(s, p):
    s = s.dropna()
    return float(np.percentile(s, p)) if len(s) else np.nan


def group_review(ctx, patches):
    # pregled patcheva po statističkim grupama, za ručnu provjeru
    cfg = ctx.cfg
    px_cols = [f"px_{c}" for c in range(cfg.N_CLASSES)]
    total = cfg.PATCH * cfg.PATCH
    idx = {name: c for c, name in cfg.CLASS_NAMES.items()}
    Pg = patches[patches.split.isin(SPLIT_NAMES)].copy()
    Pg["ignore_share"] = Pg["px_ignore"] / total
    Pg["road_share"] = Pg[f"px_{idx['road']}"] / total
    Pg["has_b"] = Pg["px_1"] >= cfg.MIN_BUILDING_PX_FOR_QC
    b_rows = Pg[Pg.has_b]
    bs40, bs60, bs90 = _pct(b_rows.building_share, 40), _pct(b_rows.building_share, 60), _pct(b_rows.building_share, 90)
    rs90 = _pct(Pg[Pg.road_share > 0].road_share, 90)
    ev10, ev90 = _pct(b_rows.evid_ratio, 10), _pct(b_rows.evid_ratio, 90)
    flagged = Pg.qc_homogeneous | Pg.qc_low_evidence
    hf = cfg.HOMOGENEOUS_FRAC
    groups = {"homogena_voda": (Pg.homogeneity >= hf) & (Pg.dominant_class == idx["water"])}
    if "vegetation" in idx:                                  # v3 nema posebnu klasu vegetation
        groups["homogena_vegetacija"] = (Pg.homogeneity >= hf) & (Pg.dominant_class == idx["vegetation"])
    groups |= {
        "homogen_background": (Pg.homogeneity >= hf) & (Pg.dominant_class == 0),
        "tipicni": (Pg.homogeneity < hf) & Pg.has_b & Pg.building_share.between(bs40, bs60),
        "najgusca_izgradnja": Pg.has_b & (Pg.building_share >= bs90),
        "put_bogati": (Pg.road_share >= rs90),
        "najslabiji_dokaz": Pg.has_b & (Pg.evid_ratio <= ev10),
        "najjaci_dokaz": Pg.has_b & (Pg.evid_ratio >= ev90),
        "visok_ignore": Pg.ignore_share > 0.30,
        "zaglacena_zona": Pg.smooth_zone,
        "val_oznaceni": (Pg.split == "val") & flagged,
        "test_oznaceni": (Pg.split == "test") & flagged,
    }
    rng_g = np.random.default_rng(cfg.SEED + 30)
    summary_rows, sample_rows, geoms_g = [], [], []
    for name, mask_g in groups.items():
        sub = Pg[mask_g.fillna(False)]
        if len(sub) < 3:
            continue
        sh = sub[px_cols].sum() / sub[px_cols].sum().sum()
        summary_rows.append({"grupa": name, "patcheva": len(sub), "train/val/test": "/".join(str(int((sub.split == s).sum())) for s in SPLIT_NAMES),
                             **{cfg.CLASS_NAMES[c] + " %": round(100 * sh.iloc[c], 1) for c in range(cfg.N_CLASSES)},
                             "ignore %": round(100 * sub.ignore_share.mean(), 1), "evid_ratio (medijana)": round(float(sub.evid_ratio.median()), 2)})
        pick = sub.iloc[rng_g.permutation(len(sub))[:min(cfg.GROUP_SAMPLE_N, len(sub))]]
        for t in pick.itertuples(index=False):
            sample_rows.append(dict(grupa=name, patch_id=t.patch_id, split=t.split, label_type=t.label_type, sample_weight=t.sample_weight,
                                    building_share=round(t.building_share, 3), road_share=round(t.road_share, 3), ignore_share=round(t.ignore_share, 3),
                                    evid_ratio=None if pd.isna(t.evid_ratio) else round(float(t.evid_ratio), 3)))
            geoms_g.append(box(*rwin.bounds(Window(t.tile_j * cfg.PATCH, t.tile_i * cfg.PATCH, cfg.PATCH, cfg.PATCH), ctx.transform)))
        plots.group_examples(ctx, name, sub, pick)
    ctx.tables["groups"] = pd.DataFrame(summary_rows)
    GS = pd.DataFrame(sample_rows)
    qgis = ctx.dirs["qgis"]
    GS.to_csv(qgis / "group_samples.csv", index=False)
    gpd.GeoDataFrame(GS, geometry=geoms_g, crs=ctx.raster_crs).to_file(qgis / "group_samples.gpkg", driver="GPKG")
    pd.DataFrame({"patch_id": GS.patch_id, "grupa": GS.grupa, "split": GS.split, "verdict": "", "notes": ""}).to_csv(qgis / "group_review_template.csv", index=False)
    for f_ in ("group_samples.csv", "group_samples.gpkg", "group_review_template.csv"):
        ctx.manifest.register(qgis / f_)


def md_table(df_):
    cols_ = list(df_.columns)
    lines = ["| " + " | ".join(map(str, cols_)) + " |", "|" + "|".join(["---"] * len(cols_)) + "|"]
    for _, r_ in df_.iterrows():
        lines.append("| " + " | ".join(str(r_[c_]) for c_ in cols_) + " |")
    return "\n".join(lines)


def _limitations(ctx):
    limits = []
    if ctx.verdicts is None:
        limits.append("Vizuelna QGIS ocjena nije urađena (`qgis_verdicts.csv` ne postoji); prag QC-a je nekalibrisan.")
    if not ctx.measured_width:
        limits.append("Širine puteva su pretpostavljene (`road_widths_measured.csv` ne postoji).")
    if ctx.manual is None:
        limits.append("Nema referentnog ručnog mjerenja pomaka (`qgis_offset_measurements.csv`): tolerancija nije izmjerena, evaluacija koristi mrežu tolerancija.")
    if not ctx.shift_applied:
        limits.append("Zajednički pomak nije korigovan; odsustvo detekcije nije dokaz da je pomak nula.")
    limits.append("Jedna scena (jedan ortofoto): rezultati ne dokazuju generalizaciju na druge lokacije.")
    limits.append("Val i test sadrže ograničen broj nezavisnih H3 ćelija; intervali pouzdanosti su široki i optimistični zbog prostorne autokorelacije.")
    limits.append("Oznake su iz OSM-a (slab nadzor): evaluacija mjeri slaganje sa OSM-om, uz toleranciju iz tolerances.json.")
    if ctx.cfg.DEBUG_MAX_TILES:
        limits.append(f"DEBUG režim: samo {ctx.cfg.DEBUG_MAX_TILES} prozora; brojke nisu reprezentativne.")
    return limits


def _dataset_card(ctx, counts, balance, leak_final, limits):
    cfg, tol, stack, Q = ctx.cfg, ctx.tolerances, ctx.stack, ctx.Q
    exg_thr, ign = ctx.exg_thr, ctx.ign_tab
    classes = ""
    if cfg.CLASS_REMAP is not None:
        osm = ["background", "building", "vegetation", "road", "water"]
        classes = ("\n## Klase\n" + ", ".join(f"{c} {n}" for c, n in cfg.CLASS_NAMES.items()) + ". Preslikavanje OSM klasa: "
                   + ", ".join(f"{o} → {cfg.CLASS_NAMES[t]}" for o, t in zip(osm, cfg.CLASS_REMAP))
                   + ". Klasa background zato uključuje i OSM vegetaciju.\n")
    smoothing = (f"σ = {cfg.SIGMA_SMOOTH} px na {int(Q.smooth_zone.sum())} train patcheva; val/test tvrdi" if cfg.SMOOTHING
                 else "isključeno; svi skupovi imaju samo tvrde maske")
    card = f"""# Dataset card: OSM-supervised ortho segmentation ({cfg.DATASET_VERSION})

Generisano: {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} · seed {cfg.SEED} · CRS {ctx.raster_crs.to_string()} · {ctx.res} m/px · patch {cfg.PATCH}×{cfg.PATCH}
{classes}
## Sastav
{md_table(pd.DataFrame([{'split': k, 'patcheva': v} for k, v in counts.items()]))}

## Klasni balans (% piksela, 95% interval po H3 ćelijama)
{md_table(balance)}

## Granice i tolerancije (izvedene iz podataka)
* tolerancije za evaluaciju (mreža): **{tol['tolerance_grid_px']} px**; izmjerena tolerancija: {tol['tau_measured_px']} ({tol['tau_source']})
* zajednički pomak maske: primijenjen ({tol['shift_applied_px'][0]:+.1f}, {tol['shift_applied_px'][1]:+.1f}) px; izvor: {tol['shift_source']}; agregirana pretraga: pik ({stack['dx']:+d}, {stack['dy']:+d}) px, p = {stack['p_value']:.4f}, detektovan: {ctx.stack_detected}
* odluka: {tol['decision_note']}
* ExG: {'isključeno' if exg_thr is None else f'prag {exg_thr:.3f} (FPR {cfg.EXG_FPR:.0%} na zgradama i putevima)'}; ignore ukupno {ign.loc['ignore ukupno', '% piksela']:.1f}% piksela, background {ign.loc['background (konačno)', '% piksela']:.1f}%
* jedinica podjele: {getattr(ctx, 'split_unit_desc', f'H3 rezolucija {ctx.split_res}')}
* filtracija zgrada: površina < {cfg.MIN_AREA_M2:.0f} m² ili elongation > {cfg.MAX_ELONGATION:.0f} → ignore
* prag ExG za nemapirano zelenilo: {exg_thr if exg_thr is None else round(exg_thr, 3)}
* QC prag (evid_ratio ≤ {ctx.low_evid_thr:.3f}): {ctx.thr_source}
* zaglađivanje: {smoothing}

## Split
H3 rezolucija {cfg.H3_RES}, podjela po ćelijama, zaštitni prsten {cfg.BUFFER_TILES} patch. Provjere: {json.dumps({k: v for k, v in leak_final.items() if k != 'ok'})}

## Ograničenja
""" + "\n".join(f"* {x}" for x in limits) + "\n"
    (ctx.out / "dataset_card.md").write_text(card, encoding="utf-8")
    ctx.manifest.register(ctx.out / "dataset_card.md")


def _output_hashes(ctx):
    out = ctx.out
    rows = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or "osm_cache" in p.parts or p.name == "outputs_hashes.csv":
            continue
        rel = p.relative_to(out)
        if rel.parts[0] in BIG_DIRS:
            continue
        rows.append({"path": str(rel).replace("\\", "/"), "sha256": sha256_file(p), "bytes": p.stat().st_size})
    for d_, pat in BIG_DIRS.items():
        if (out / d_).exists():
            rows.append({"path": d_ + "/ (hash direktorijuma)", "sha256": sha256_dir(out / d_, pat), "bytes": sum(f.stat().st_size for f in (out / d_).glob(pat))})
    pd.DataFrame(rows).to_csv(out / "outputs_hashes.csv", index=False)
    ctx.manifest.data["derived"]["dataset_hash"] = hashlib.sha256("".join(r["sha256"] for r in rows).encode()).hexdigest()


def run(ctx):
    cfg = ctx.cfg
    patches = _final_table(ctx)
    ctx.patches = patches

    # ponovna provjera curenja na konačnoj tabeli i hash maski
    leak_final = leakage_checks(patches, cfg.PATCH, cfg.BUFFER_TILES)
    assert leak_final["ok"], f"konačna provjera curenja pala: {leak_final}"
    hash_now = {s: split_mask_hash(patches, s, ctx.dirs["masks"]) for s in SPLIT_NAMES}
    assert hash_now == ctx.mask_hash_at_split, "maske su se promijenile od splita"

    balance = _class_balance(ctx, patches)
    ctx.tables["class_balance"] = balance
    counts = patches.split.value_counts().to_dict()
    derived = ctx.manifest.data["derived"]
    report = {"leakage_checks_at_split": ctx.leak, "leakage_checks_final": leak_final, "mask_hash_at_split": ctx.mask_hash_at_split,
              "mask_hash_final": hash_now, "mask_hash_unchanged": hash_now == ctx.mask_hash_at_split, "patch_counts": counts,
              "split_search_score": ctx.split_score, "buffer_tiles": cfg.BUFFER_TILES, "tolerances": ctx.tolerances, "qc": derived["qc"],
              "smoothing": derived["smoothing"], "class_balance": balance.to_dict(orient="records")}
    write_json(report, ctx.out / "leakage_report.json")
    ctx.manifest.register(ctx.out / "leakage_report.json", "dokaz bez curenja i nepromijenjenosti val/test maski")

    group_review(ctx, patches)
    limits = _limitations(ctx)
    _dataset_card(ctx, counts, balance, leak_final, limits)
    _output_hashes(ctx)
    ctx.manifest.save()
    ctx.tables["limitations"] = limits
    reqs = [x if x[1] != "smooth" or cfg.SMOOTHING else (x[0], x[1], "isključeno; efekat se mjeri posebnim treningom (docs/dnevnik.md)")
            for x in REQUIREMENTS]
    ctx.tables["requirements"] = pd.DataFrame(reqs, columns=["zahtjev", "korak", "izlaz"])
