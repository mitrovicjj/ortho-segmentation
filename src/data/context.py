"""Stanje jednog izvršavanja: konfiguracija, putanje, manifest i rezultati koraka."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import Config
from src.provenance import Manifest

OUTPUT_DIRS = {"osm_raw": "osm_raw", "osm_cache": "osm_cache", "layers": "layers", "alignment": "alignment", "images": "images",
               "masks": "masks", "masks_soft": "masks_soft_sigma2", "qgis": "qgis_visual_check", "calib": "qc_calibration",
               "figures": "figures"}


class Context:
    """Koraci čitaju i upisuju rezultate kao atribute, npr. `ctx.layers` poslije koraka `clean`."""

    def __init__(self, cfg: Config, out: Path, ortho_path: Path, figures: bool = True):
        self.cfg, self.out, self.ortho_path, self.figures = cfg, Path(out), Path(ortho_path), figures
        self.dirs = {k: self.out / v for k, v in OUTPUT_DIRS.items()}
        for k, d in [("out", self.out), *self.dirs.items()]:
            if k == "masks_soft" and not cfg.SMOOTHING:      # bez zaglađivanja nema ni direktorijuma za soft maske
                continue
            d.mkdir(parents=True, exist_ok=True)
        self.manifest = Manifest(self.out, cfg)
        self.manifest.save()
        self.tables: dict[str, Any] = {}          # tabele za prikaz u notebookovima

    def figure(self, name):
        return self.dirs["figures"] / name
