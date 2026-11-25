"""Pokretanje pripreme skupa: `python -m src.pipeline <korak> [--version v2|v3]`.

Koraci dijele stanje u memoriji, pa komanda izvršava sve korake do i uključujući `<korak>`. Slike i maske se ne
generišu ponovo ako se potpis poklapa (vidi `src/data/patches.py`). OSM snapshot se uvijek uzima iz zamrznutog v2
skupa, pa v2 i v3 imaju iste ulaze.

* v2: izlaz po defaultu ide u `outputs/dataset_v2_repro`. Upis u `outputs/dataset_v2` se uvijek odbija.
* v3: izlaz po defaultu ide u `outputs/dataset_v3`. Taj direktorijum se može napraviti samo jednom: ako već postoji
  (`manifest.json`), upis se odbija, a ponavljanje ide u drugi `--out`.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

from src.config import Config, config_for

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "outputs" / "dataset_v2"
CREATE_ONCE = [ROOT / "outputs" / "dataset_v3"]
STEPS = ["ortho", "osm", "clean", "align", "rasterize", "patches", "split", "visual", "qc", "smooth", "report"]


def step_functions():
    from src.data import align, clean, ortho, osm, patches, plots, qc, rasterize, report, smooth, split

    def ortho_step(ctx):
        ortho.run(ctx)
        plots.scene_overview(ctx)

    def clean_step(ctx):
        clean.run(ctx)
        plots.building_filter(ctx)

    return {"ortho": ortho_step, "osm": osm.run, "clean": clean_step, "align": align.run, "rasterize": rasterize.run, "patches": patches.run,
            "split": split.run, "visual": qc.visual_sample, "qc": qc.run, "smooth": smooth.run, "report": report.run}


def default_out(cfg):
    if cfg.DATASET_VERSION == "v2":
        return ROOT / "outputs" / ("dataset_v2_debug" if cfg.DEBUG_MAX_TILES else "dataset_v2_repro")
    return ROOT / "outputs" / (f"dataset_{cfg.DATASET_VERSION}_debug" if cfg.DEBUG_MAX_TILES else f"dataset_{cfg.DATASET_VERSION}")


def check_out(out):
    p = Path(out).resolve()
    if p == FROZEN.resolve():
        raise ValueError(f"{FROZEN} je zamrznut skup i ne smije biti izlaz; izaberi drugi --out")
    for d in CREATE_ONCE:
        if p == d.resolve() and (p / "manifest.json").exists():
            raise ValueError(f"{d} već postoji i zamrznut je; za ponavljanje izaberi drugi --out (npr. {d.name}_repro)")


def run_until(step, cfg=None, out=None, ortho_path=None, osm_from=FROZEN / "osm_raw", figures=True):
    from src.data.context import Context

    cfg = cfg or Config()
    out = Path(out) if out else default_out(cfg)
    check_out(out)
    ctx = Context(cfg, out, Path(ortho_path) if ortho_path else ROOT / "data" / "campus.tif", figures=figures)
    if osm_from:
        for f in Path(osm_from).iterdir():
            shutil.copy2(f, ctx.dirs["osm_raw"] / f.name)
    functions = step_functions()
    for name in STEPS[:STEPS.index(step) + 1]:
        print(f"=== korak {name} ===", flush=True)
        functions[name](ctx)
    return ctx


def main(argv=None):
    parser = argparse.ArgumentParser(description="Priprema skupa, koraci se izvršavaju redom do izabranog koraka")
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--version", choices=["v2", "v3"], default="v2", help="verzija skupa (default v2)")
    parser.add_argument("--out", type=Path, help="izlazni direktorijum (default zavisi od verzije); zamrznuti skupovi su zabranjeni")
    parser.add_argument("--osm-from", type=Path, default=FROZEN / "osm_raw", help="direktorijum sa sačuvanim OSM snapshotom")
    parser.add_argument("--debug-tiles", type=int, help="probni režim na povezanom dijelu scene")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    cfg = config_for(args.version, DEBUG_MAX_TILES=args.debug_tiles)
    run_until(args.step, cfg, args.out, osm_from=args.osm_from, figures=not args.no_figures)


if __name__ == "__main__":
    main()
