"""Pokretanje pripreme skupa: `python -m src.pipeline <korak>`.

Koraci dijele stanje u memoriji, pa komanda izvršava sve korake do i uključujući `<korak>`. Slike i maske se ne
generišu ponovo ako se potpis poklapa (vidi `src/data/patches.py`). Izlaz po defaultu ide u `outputs/dataset_v2_repro`,
a OSM snapshot se uzima iz zamrznutog skupa. Upis u `outputs/dataset_v2` se odbija.
"""
from __future__ import annotations

import argparse
import shutil
from dataclasses import replace
from pathlib import Path

import matplotlib

from src.config import Config

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "outputs" / "dataset_v2"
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
    return ROOT / "outputs" / ("dataset_v2_debug" if cfg.DEBUG_MAX_TILES else "dataset_v2_repro")


def check_out(out):
    if Path(out).resolve() == FROZEN.resolve():
        raise ValueError(f"{FROZEN} je zamrznut skup i ne smije biti izlaz; izaberi drugi --out")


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
    parser.add_argument("--out", type=Path, help="izlazni direktorijum (default outputs/dataset_v2_repro); zamrznuti skup je zabranjen")
    parser.add_argument("--osm-from", type=Path, default=FROZEN / "osm_raw", help="direktorijum sa sačuvanim OSM snapshotom")
    parser.add_argument("--debug-tiles", type=int, help="probni režim na povezanom dijelu scene")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    cfg = replace(Config(), DEBUG_MAX_TILES=args.debug_tiles)
    run_until(args.step, cfg, args.out, osm_from=args.osm_from, figures=not args.no_figures)


if __name__ == "__main__":
    main()
