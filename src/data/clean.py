"""Korak clean: čišćenje OSM slojeva. Svaka odluka o objektu se upisuje u `layer_filter_log.csv`."""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely import make_valid

ROAD_TYPES = ["motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
              "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service"]
PATH_TYPES = ["footway", "path", "cycleway", "steps", "track", "pedestrian", "bridleway", "corridor"]
# pretpostavljene širine (m) po tipu puta, dok se ne popuni qc_calibration/road_widths_measured.csv
ROAD_WIDTH_ASSUMED = {"motorway": 12.0, "motorway_link": 8.0, "trunk": 10.0, "trunk_link": 7.0, "primary": 9.0,
                      "primary_link": 6.5, "secondary": 7.5, "secondary_link": 6.0, "tertiary": 6.5, "tertiary_link": 5.0,
                      "unclassified": 5.0, "residential": 5.5, "living_street": 4.5, "service": 3.5}
PATH_WIDTH_ASSUMED = {"footway": 2.0, "path": 2.0, "cycleway": 2.5, "steps": 2.0, "track": 3.5, "pedestrian": 4.0,
                      "bridleway": 2.5, "corridor": 2.0}
FALLBACK_WIDTH = 5.0
WATER_WIDTH_ASSUMED = {"river": 10.0, "canal": 6.0, "stream": 2.0, "drain": 2.0, "ditch": 1.5}


class FilterLog:
    """Svaka odluka o odbacivanju ili ignorisanju objekta: sloj, osm id, pravilo, vrijednost, prag, akcija."""

    def __init__(self):
        self.rows = []

    def add(self, layer, ids, rule, values, threshold, action):
        ids = list(ids)
        values = list(values) if hasattr(values, "__iter__") and not isinstance(values, str) else [values] * len(ids)
        for i, v in zip(ids, values):
            self.rows.append(dict(layer=layer, osm_id=i, rule=rule, value=v, threshold=threshold, action=action))


def col(g, c):
    # kolona ako postoji, inače NaN (OSM sloj ne mora imati svaki tag)
    return g[c] if c in g.columns else pd.Series(np.nan, index=g.index)


def elongation_ratio(geom):
    # odnos duže i kraće stranice minimalnog rotiranog pravougaonika; degenerisan oblik = beskonačno
    rect = geom.minimum_rotated_rectangle
    if rect.is_empty or rect.geom_type != "Polygon":
        return float("inf")
    xy = np.asarray(rect.exterior.coords)[:4 + 1]
    edges = np.sort(np.hypot(*np.diff(xy, axis=0).T)[:4])
    return float("inf") if edges[0] <= 0 else float(edges[-1] / edges[0])


def explode_to(g, geom_types):
    # razlaže Multi* i kolekcije; zadržava samo tražene tipove
    g = g.explode(index_parts=False).reset_index(drop=True)
    return g[g.geom_type.isin(geom_types)].copy()


def repair(g):
    bad = ~g.is_valid
    if bad.any():
        g = g.copy()
        g.loc[bad, "geometry"] = g.loc[bad, "geometry"].apply(make_valid)
    return g, int(bad.sum())


def _clean_buildings(ctx, log):
    cfg = ctx.cfg
    b = ctx.raw["buildings"].copy()
    n_raw = len(b)
    b = b[b.geometry.notna() & ~b.geometry.is_empty].copy()
    not_poly = ~b.geom_type.isin(["Polygon", "MultiPolygon"])
    log.add("buildings", b.loc[not_poly, "id"], "nije_poligon", b.loc[not_poly].geom_type, "Polygon/MultiPolygon", "odbačeno")
    b = b[~not_poly]
    b, n_repaired = repair(b)
    n_multi = int((b.geom_type == "MultiPolygon").sum())
    b = explode_to(b, ["Polygon"])

    b["area_m2"] = b.geometry.area
    b["elongation"] = b.geometry.apply(elongation_ratio)
    noise_small = b["area_m2"] < cfg.MIN_AREA_M2
    noise_elong = b["elongation"] > cfg.MAX_ELONGATION
    log.add("buildings", b.loc[noise_small, "id"], "povrsina_manja_od_praga", b.loc[noise_small, "area_m2"].round(2), cfg.MIN_AREA_M2, "ignore")
    log.add("buildings", b.loc[noise_elong & ~noise_small, "id"], "elongation_veci_od_praga", b.loc[noise_elong & ~noise_small, "elongation"].round(2), cfg.MAX_ELONGATION, "ignore")
    noise, ok = b[noise_small | noise_elong].copy(), b[~(noise_small | noise_elong)].copy()
    ctx.buildings_all = b.copy()              # za histograme
    ctx.tables["buildings"] = pd.Series({
        "sirovih objekata": n_raw, "nije poligon (odbačeno)": int(not_poly.sum()), "popravljenih nevalidnih": n_repaired,
        "razloženih MultiPolygon": n_multi, "poligona poslije razlaganja": len(b), f"< {cfg.MIN_AREA_M2:.0f} m² (ignore)": int(noise_small.sum()),
        f"elongation > {cfg.MAX_ELONGATION:.0f} (ignore)": int((noise_elong & ~noise_small).sum()), "zgrada u sloju building": len(ok)}).to_frame("zgrade")
    assert len(ok) + len(noise) == len(b), "svaki poligon je ili zadržan ili ignorisan"
    return ok, noise


def _clean_roads(ctx, log):
    cfg = ctx.cfg
    r = ctx.raw["roads"].copy()
    r = r[r.geometry.notna() & ~r.geometry.is_empty].copy()
    r, _ = repair(r)
    r = r.explode(index_parts=False).reset_index(drop=True)   # MultiLineString -> LineString
    is_line = r.geom_type == "LineString"
    log.add("roads", r.loc[~is_line, "id"], "nije_linija", r.loc[~is_line].geom_type, "LineString", "odbačeno")
    r = r[is_line].copy()

    tunnel = col(r, "tunnel").notna() & ~col(r, "tunnel").isin(["no"])
    r["is_bridge"] = col(r, "bridge").notna() & ~col(r, "bridge").isin(["no"])
    log.add("roads", r.loc[tunnel, "id"], "tunel", r.loc[tunnel, "tunnel"], "tunnel != no", "odbačeno")
    r = r[~tunnel].copy()
    hw = col(r, "highway")

    # izmjerene širine (ako je šablon popunjen): medijana po tipu puta
    measured_path = ctx.dirs["calib"] / "road_widths_measured.csv"
    ctx.measured_width = {}
    if measured_path.exists():
        mw = pd.read_csv(measured_path).dropna(subset=["width_m"])
        ctx.measured_width = mw.groupby("highway")["width_m"].median().to_dict()

    def road_width(h):
        if h in ctx.measured_width:
            return ctx.measured_width[h], "izmjereno"
        if h in ROAD_WIDTH_ASSUMED:
            return ROAD_WIDTH_ASSUMED[h], "pretpostavka"
        return FALLBACK_WIDTH, "fallback"

    drive, paths = r[hw.isin(ROAD_TYPES)].copy(), r[hw.isin(PATH_TYPES)].copy()
    other = r[~hw.isin(ROAD_TYPES + PATH_TYPES)]
    log.add("roads", other["id"], "highway_tip_nije_obuhvacen", col(other, "highway"), "ROAD_TYPES|PATH_TYPES", "odbačeno")

    road_lines = drive.copy()                                 # linije prije buffera, za šablon mjerenja širine
    wd = drive["highway"].map(road_width)
    drive["width_m"] = [w for w, _ in wd]
    drive["width_source"] = [s for _, s in wd]
    drive["geometry"] = drive.geometry.buffer(drive["width_m"] / 2.0, cap_style="flat")
    roads_ok = drive[["id", "highway", "width_m", "width_source", "is_bridge", "geometry"]].copy()

    paths["width_m"] = paths["highway"].map(PATH_WIDTH_ASSUMED).fillna(FALLBACK_WIDTH)
    paths["geometry"] = paths.geometry.buffer(paths["width_m"] / 2.0, cap_style="flat")
    log.add("roads", paths["id"], "staza_nepouzdana_sirina", paths["highway"], "PATH_TYPES", "ignore")
    paths_ignore = paths[["id", "geometry"]].assign(reason="staza")

    # šablon za ručno mjerenje širine puta u QGIS-u (po 8 nasumičnih tačaka po tipu puta)
    rng_w = np.random.default_rng(cfg.SEED + 1)
    rows = []
    for h, grp in road_lines.groupby("highway"):
        pick = grp.sample(n=min(8, len(grp)), random_state=int(rng_w.integers(1e9)))
        for _, row in pick.iterrows():
            p = row.geometry.interpolate(float(rng_w.uniform(0.2, 0.8)), normalized=True)
            lo, la = ctx.to4326.transform(p.x, p.y)
            rows.append(dict(highway=h, osm_id=row["id"], x=round(p.x, 2), y=round(p.y, 2), lon=round(lo, 7), lat=round(la, 7), width_m=""))
    pd.DataFrame(rows).to_csv(ctx.dirs["calib"] / "road_width_template.csv", index=False)
    assert (roads_ok["width_m"] > 0).all()
    return roads_ok, paths_ignore


def _clean_water(ctx, log):
    w = ctx.raw["water"].copy()
    w = w[w.geometry.notna() & ~w.geometry.is_empty].copy()
    w, _ = repair(w)
    w = w.explode(index_parts=False).reset_index(drop=True)

    nat, wtr, ww = col(w, "natural"), col(w, "water"), col(w, "waterway")
    poly = w.geom_type == "Polygon"
    water_poly = poly & ((nat == "water") | (ww == "riverbank") | (wtr.notna() & (nat != "wetland")))
    wetland_poly = poly & (nat == "wetland")
    water_line = (w.geom_type == "LineString") & ww.isin(["river", "canal", "stream", "drain", "ditch"])

    water_ok = w[water_poly][["id", "geometry"]].copy()
    wl = w[water_line].copy()
    wl["geometry"] = wl.geometry.buffer(ww[water_line].map(WATER_WIDTH_ASSUMED) / 2.0, cap_style="flat")
    log.add("water", wl["id"], "linijski_tok_nepoznata_sirina", ww[water_line], "waterway linija", "ignore")
    log.add("water", w.loc[wetland_poly, "id"], "mocvara_nejasna_granica", "wetland", "natural=wetland", "ignore")
    rest = ~(water_poly | wetland_poly | water_line)
    log.add("water", w.loc[rest, "id"], "tip_nije_obuhvacen", w.loc[rest].geom_type, "-", "odbačeno")
    water_ignore = pd.concat([wl[["id", "geometry"]].assign(reason="linijski_tok"),
                              w[wetland_poly][["id", "geometry"]].assign(reason="mocvara")], ignore_index=True)
    return water_ok, water_ignore


def _clean_vegetation(ctx, log):
    cfg = ctx.cfg
    v = ctx.raw["vegetation"].copy()
    v = v[v.geometry.notna() & ~v.geometry.is_empty].copy()
    v, _ = repair(v)
    v = v.explode(index_parts=False).reset_index(drop=True)
    lu, le, na = col(v, "landuse"), col(v, "leisure"), col(v, "natural")
    is_veg_tag = lu.isin(cfg.VEG_LANDUSE) | le.isin(cfg.VEG_LEISURE) | na.isin([t for t in cfg.VEG_NATURAL if t != "tree_row"])
    veg_poly = (v.geom_type == "Polygon") & is_veg_tag
    tree_row = (v.geom_type == "LineString") & (na == "tree_row")
    veg_ok = v[veg_poly][["id", "geometry"]].copy()
    tr = v[tree_row][["id", "geometry"]].copy()
    tr["geometry"] = tr.geometry.buffer(1.25, cap_style="flat")
    veg_ok = pd.concat([veg_ok, tr], ignore_index=True)
    rest = ~(veg_poly | tree_row)
    log.add("vegetation", v.loc[rest, "id"], "tag_ili_geometrija_nije_obuhvacena", v.loc[rest].geom_type, "-", "odbačeno")
    return veg_ok


def run(ctx):
    log = FilterLog()
    buildings_ok, buildings_noise = _clean_buildings(ctx, log)
    roads_ok, paths_ignore = _clean_roads(ctx, log)
    water_ok, water_ignore = _clean_water(ctx, log)
    veg_ok = _clean_vegetation(ctx, log)

    ignore_layer = pd.concat([buildings_noise[["id", "geometry"]].assign(reason="zgrada_sum"), paths_ignore[["id", "geometry"]].assign(reason="staza"),
                              water_ignore[["id", "geometry", "reason"]]], ignore_index=True)
    layers = {   # konačni slojevi u CRS-u ortofota (prije eventualne korekcije pomaka u koraku align)
        "buildings": buildings_ok[["id", "area_m2", "elongation", "geometry"]].reset_index(drop=True), "roads": roads_ok.reset_index(drop=True),
        "vegetation": veg_ok.reset_index(drop=True), "water": water_ok.reset_index(drop=True), "ignore": ignore_layer.reset_index(drop=True)}
    for k in list(layers):
        g = layers[k]
        g = g[g.geometry.notna() & ~g.geometry.is_empty]      # buffer linije nulte dužine daje praznu geometriju
        g, _ = repair(g)
        g = explode_to(g, ["Polygon"]).reset_index(drop=True)
        layers[k] = g.set_crs(ctx.raster_crs, allow_override=True)
        assert layers[k].geometry.is_valid.all() and not layers[k].geometry.is_empty.any(), f"sloj {k}: nevalidna ili prazna geometrija"
    ctx.layers = layers

    flog = pd.DataFrame(log.rows)
    flog.to_csv(ctx.out / "layer_filter_log.csv", index=False)
    ctx.manifest.register(ctx.out / "layer_filter_log.csv", "sva odbacivanja/ignorisanja objekata sa razlogom i pragom")
    ctx.tables["filter_log"] = flog.groupby(["layer", "rule", "action"]).size().rename("objekata").to_frame()
    assert (flog[["layer", "rule", "threshold", "action"]].notna().all()).all(), "svaki zapis mora imati razlog, prag i akciju"
    n_noise_logged = int(flog[(flog.layer == "buildings") & flog.action.eq("ignore")].shape[0])
    assert n_noise_logged == len(buildings_noise), "svaka odbačena zgrada mora biti zapisana"
    ctx.manifest.save()
