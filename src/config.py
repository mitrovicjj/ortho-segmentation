"""Sve konstante pipeline-a na jednom mjestu.

`Config()` sa podrazumijevanim vrijednostima je tačno konfiguracija skupa `dataset_v2`. Nazivi su isti kao u
`legacy/notebooks/dataset_preparation.ipynb`, da se svaka vrijednost može pratiti unazad.
"""
from __future__ import annotations

from dataclasses import dataclass, field

IGNORE = 255                    # vrijednost "ignoriši" u maski (ne ulazi u loss ni metrike)


def _class_names():
    return {0: "background", 1: "building", 2: "vegetation", 3: "road", 4: "water"}


def _class_colors():
    return {0: (0.15, 0.15, 0.15), 1: (0.90, 0.10, 0.29), 2: (0.24, 0.71, 0.29),
            3: (1.00, 0.88, 0.10), 4: (0.00, 0.51, 0.78), IGNORE: (0.75, 0.75, 0.75)}


@dataclass(frozen=True)
class Config:
    # ---- režim rada ---------------------------------------------------------------------------------------------
    DEBUG_MAX_TILES: int | None = None      # npr. 120: probna verzija na povezanom dijelu scene; None = cijeli skup
    FORCE_OSM_DOWNLOAD: bool = False        # True: ponovo preuzmi OSM (inače se koristi sačuvan snapshot)
    FORCE_REBUILD_TILES: bool = False       # True: ponovo generiši slike i maske
    SAVE_IMAGES: bool = True

    # ---- opšti parametri ----------------------------------------------------------------------------------------
    SEED: int = 42                          # svaki korak izvodi svoj generator iz ovog seed-a
    PATCH: int = 640                        # veličina patcha u pikselima (profesorov zahtjev)
    H3_RES: int = 9                         # H3 rezolucija ID-a patcha
    EXPECTED_CRS: str = "EPSG:32634"

    # ---- klase --------------------------------------------------------------------------------------------------
    CLASS_NAMES: dict = field(default_factory=_class_names)
    CLASS_COLORS: dict = field(default_factory=_class_colors)
    N_CLASSES: int = 5

    # ---- OSM ----------------------------------------------------------------------------------------------------
    VEG_LANDUSE: tuple = ("forest", "grass", "meadow", "orchard", "vineyard", "village_green", "recreation_ground")
    VEG_LEISURE: tuple = ("park", "garden", "nature_reserve")
    VEG_NATURAL: tuple = ("wood", "scrub", "grassland", "heath", "tree_row")

    # ---- čišćenje slojeva ---------------------------------------------------------------------------------------
    MIN_AREA_M2: float = 20.0               # profesor: poligon manji od 20 m² je šum
    MAX_ELONGATION: float = 10.0            # profesor: elongation ratio veći od 10 je šum

    # ---- provjera poravnanja ------------------------------------------------------------------------------------
    CANNY_LOW: int = 50                     # pragovi kao u OpenCV Canny na uint8 slici (nenormalizovan Sobel)
    CANNY_HIGH: int = 150
    CANNY_SIGMA: float = 1.4
    PROF_TILES: int = 50                    # profesor: slučajni uzorak od 50 patcheva za Canny provjeru
    ALIGN_TILES: int = 120                  # prozora za agregiranu pretragu pomaka (uključuje PROF_TILES)
    ALIGN_VERIFY_TILES: int = 20            # prozora za ponovnu provjeru poslije korekcije
    ALIGN_MARGIN_PX: int = 64               # margina oko patcha, da pretraga ±SEARCH stane
    SEARCH_RADIUS_PX: int = 30              # pretraga pomaka ±30 px (±3 m)
    ALIGN_MIN_AREA_M2: float = 50.0         # za mjerenje pomaka koriste se samo zgrade >= 50 m²
    N_NULL_PER_BUILDING: int = 10           # nasumičnih položaja po zgradi za nultu raspodjelu
    PROF_BUFFER_PX: int = 20                # pojas oko OSM granice u profesorovoj metrici
    DISTANCE_THRESHOLD_PX: float = 3.0      # profesor: srednja udaljenost > 3 px = sistemski pomak
    MIN_SHIFT_PX: float = 1.0               # najmanji pomak koji se korigira
    N_BOOT: int = 2000                      # bootstrap za interval pouzdanosti (ručno mjerenje)
    N_NULL_REPS: int = 500                  # replika nulte raspodjele za značajnost pika
    N_BOOT_LOC: int = 500                   # bootstrap za interval položaja pika
    STACK_P_ALPHA: float = 0.01             # nivo značajnosti za detekciju zajedničkog pomaka
    MAX_CI_WIDTH_PX: float = 6.0            # pik je "lokalizovan" ako je 95% interval uži od 6 px po osi
    MIN_MANUAL: int = 20                    # najmanji broj ručnih mjerenja (QGIS)
    TOLERANCE_GRID_PX: tuple = (1, 2, 3, 5, 9)

    # ---- rasterizacija ------------------------------------------------------------------------------------------
    UNMAPPED_GREEN_AS_IGNORE: bool = True   # background piksele koji su vizuelno zeleni (ExG) označi kao ignore
    EXG_FPR: float = 0.01                   # samo 1% piksela OSM zgrada i puteva smije preći prag
    MIN_GREEN_BLOB_PX: int = 50             # zelene regije manje od 50 piksela (0.5 m²) se ne isključuju
    EXG_SAMPLE_TILES: int = 60              # broj prozora za izvođenje praga ExG
    NODATA_MAX_FRAC: float = 0.5            # prozor sa više od 50% crnih piksela se ne koristi

    # ---- split --------------------------------------------------------------------------------------------------
    SPLIT_RATIOS: dict = field(default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15})
    SPLIT_H3_RES_CANDIDATES: tuple = (9, 8)
    SPLIT_SEARCH_K: int = 5000              # broj nasumičnih dodjela jedinica po kandidatu
    BUFFER_TILES: int = 1                   # zaštitni prsten između skupova
    MIN_SPLIT_FRAC: float = 0.10            # val i test moraju imati bar 10% svih patcheva
    MIN_TRAIN_FRAC: float = 0.50            # train mora imati bar 50% svih patcheva
    BUFFER_WEIGHT: float = 0.25             # težina udjela prstena u ocjeni podjele
    MIN_UNITS_PER_SPLIT: int = 2
    NOTEBOOK_VERSION: str = "2.1"           # ulazi u potpis patcheva; mijenja se samo uz novu verziju skupa

    # ---- QC i zaglađivanje --------------------------------------------------------------------------------------
    HOMOGENEOUS_FRAC: float = 0.95          # patch sa >= 95% jedne klase je "homogen"
    HOMOGENEOUS_WEIGHT: float = 0.3         # težina uzorka za homogene train patcheve (ne brišu se)
    LOW_EVIDENCE_PCTL: int = 25             # "slab dokaz o ivicama" = ispod 25. percentila evid_ratio u train-u
    LOW_EVIDENCE_WEIGHT: float = 0.5
    MIN_BUILDING_PX_FOR_QC: int = 2000      # patch ima "zgrade" ako ima >= 2000 piksela zgrada (20 m²)
    SIGMA_SMOOTH: float = 2.0               # profesor: Gaussov kernel σ = 2 px
    SMOOTH_DENSE_PCTL: int = 70             # "intenzivna izgradnja" = udio zgrada >= 70. percentil
    SMOOTH_UNCERTAIN_PCTL: int = 50         # "nesigurno preklapanje" = evid_ratio <= medijana

    # ---- vizuelna provjera --------------------------------------------------------------------------------------
    VISUAL_CHECK_N: int = 50                # profesor: 50 slučajnih patcheva za QGIS
    GROUP_SAMPLE_N: int = 6                 # broj primjera po statističkoj grupi

    def manifest_snapshot(self):
        return dict(
            PATCH=self.PATCH, H3_RES=self.H3_RES, EXPECTED_CRS=self.EXPECTED_CRS, MIN_AREA_M2=self.MIN_AREA_M2,
            MAX_ELONGATION=self.MAX_ELONGATION, CANNY=[self.CANNY_LOW, self.CANNY_HIGH, self.CANNY_SIGMA],
            PROF_TILES=self.PROF_TILES, ALIGN_TILES=self.ALIGN_TILES, SEARCH_RADIUS_PX=self.SEARCH_RADIUS_PX,
            DISTANCE_THRESHOLD_PX=self.DISTANCE_THRESHOLD_PX, SPLIT_RATIOS=self.SPLIT_RATIOS,
            SPLIT_SEARCH_K=self.SPLIT_SEARCH_K, SPLIT_H3_RES_CANDIDATES=list(self.SPLIT_H3_RES_CANDIDATES),
            BUFFER_TILES=self.BUFFER_TILES, HOMOGENEOUS_FRAC=self.HOMOGENEOUS_FRAC, EXG_FPR=self.EXG_FPR,
            MIN_GREEN_BLOB_PX=self.MIN_GREEN_BLOB_PX, TOLERANCE_GRID_PX=list(self.TOLERANCE_GRID_PX),
            STACK_P_ALPHA=self.STACK_P_ALPHA, MAX_CI_WIDTH_PX=self.MAX_CI_WIDTH_PX,
            NOTEBOOK_VERSION=self.NOTEBOOK_VERSION, SIGMA_SMOOTH=self.SIGMA_SMOOTH,
            UNMAPPED_GREEN_AS_IGNORE=self.UNMAPPED_GREEN_AS_IGNORE, NODATA_MAX_FRAC=self.NODATA_MAX_FRAC)
