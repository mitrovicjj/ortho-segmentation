"""Korak osm: preuzimanje OSM slojeva ili čitanje sačuvanog snapshota."""
from __future__ import annotations

import datetime as dt
import json
import time

import geopandas as gpd

from src.provenance import sha256_file, write_json

# kolone koje zadržavamo (ostale OSM kolone nisu potrebne i samo povećavaju fajlove)
KEEP_COLS = ["element", "id", "building", "highway", "tunnel", "bridge", "layer", "surface", "natural", "water",
             "waterway", "landuse", "leisure", "wood", "name"]


def osm_queries(cfg):
    return {"buildings": {"building": True}, "roads": {"highway": True},
            "water": {"natural": ["water", "wetland"], "waterway": True, "water": True},
            "vegetation": {"landuse": list(cfg.VEG_LANDUSE), "leisure": list(cfg.VEG_LEISURE), "natural": list(cfg.VEG_NATURAL)}}


def _download_layer(ox, bbox, name, tags, tries=3):
    last = None
    for k in range(tries):
        try:
            return ox.features.features_from_bbox(bbox=bbox, tags=tags)      # bbox = (west, south, east, north)
        except Exception as e:                                                # mrežne greške su privremene
            last = e
            print(f"  pokušaj {k + 1}/{tries} nije uspio: {type(e).__name__}: {e}")
            time.sleep(5)
    raise RuntimeError(f"Preuzimanje sloja {name} nije uspjelo") from last


def _tidy_layer(g, crs):
    g = g.reset_index()                                      # osmnx indeks (element, id) postaje kolone
    g = g[[c for c in KEEP_COLS if c in g.columns] + ["geometry"]].copy()
    for c in g.columns:                                      # liste i rječnici se ne mogu upisati u GeoJSON
        if c != "geometry" and g[c].map(lambda v: isinstance(v, (list, dict, tuple, set))).any():
            g[c] = g[c].astype(str)
    return g.to_crs(crs)


def _download(ctx, queries, meta_path):
    import osmnx as ox                                       # sporo se učitava, a treba samo pri preuzimanju

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(ctx.dirs["osm_cache"])
    ox.settings.log_console = False
    ox.settings.requests_timeout = 180
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    for name, tags in queries.items():
        g = _tidy_layer(_download_layer(ox, ctx.bbox_4326, name, tags), ctx.raster_crs)
        g.to_file(ctx.dirs["osm_raw"] / f"{name}.geojson", driver="GeoJSON")
        print(f"preuzet sloj {name}: {len(g)} objekata")
    write_json({"downloaded_utc": stamp, "bbox_4326_wsen": list(ctx.bbox_4326), "queries": queries, "osmnx": ox.__version__,
                "overpass_endpoint": str(getattr(ox.settings, "overpass_url", "n/a"))}, meta_path)


def run(ctx):
    queries = osm_queries(ctx.cfg)
    raw_dir = ctx.dirs["osm_raw"]
    meta_path = raw_dir / "osm_meta.json"
    missing = not all((raw_dir / f"{n}.geojson").exists() for n in queries) or not meta_path.exists()
    if ctx.cfg.FORCE_OSM_DOWNLOAD or missing:
        _download(ctx, queries, meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ctx.raw = {}
    for name in queries:
        p = raw_dir / f"{name}.geojson"
        g = gpd.read_file(p)
        if g.crs is None:
            g = g.set_crs(ctx.raster_crs)
        ctx.raw[name] = g.to_crs(ctx.raster_crs)
        ctx.manifest.data["inputs"][f"osm_raw/{name}.geojson"] = {"sha256": sha256_file(p), "n_features": len(g), "downloaded_utc": meta["downloaded_utc"]}
        assert len(g) > 0, f"Sloj {name} je prazan"
    ctx.manifest.save()
