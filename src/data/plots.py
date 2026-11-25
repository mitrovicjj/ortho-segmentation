"""Slike koje koraci upisuju u `figures/`. Ne utiču na podatke i preskaču se ako je `ctx.figures` False."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap

from src.config import IGNORE


def _save(ctx, fig, name, dpi=110):
    fig.savefig(ctx.figure(name), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def colorize(msk, colors):
    out = np.zeros((*msk.shape, 3), np.float32)
    for c_, rgbc in colors.items():
        out[msk == c_] = rgbc
    return out


def scene_overview(ctx):
    if not ctx.figures:
        return
    patch = ctx.cfg.PATCH
    with rasterio.open(ctx.ortho_path) as src:
        f = max(1, max(ctx.width, ctx.height) // 900)
        thumb = src.read([1, 2, 3], out_shape=(3, ctx.height // f, ctx.width // f))
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(np.moveaxis(thumb, 0, -1), extent=[0, ctx.width, ctx.height, 0])
    for i in range(0, ctx.n_cols + 1, 5):
        ax.axvline(i * patch, color="w", lw=0.3, alpha=0.5)
    for j in range(0, ctx.n_rows + 1, 5):
        ax.axhline(j * patch, color="w", lw=0.3, alpha=0.5)
    ax.set_title(f"Ortofoto (smanjeno {f}x); linije = svaki 5. patch 640x640")
    ax.set_xlabel("kolona (px)")
    ax.set_ylabel("red (px)")
    _save(ctx, fig, "01_ortofoto_pregled.png")


def building_filter(ctx):
    if not ctx.figures:
        return
    cfg, b = ctx.cfg, ctx.buildings_all
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].hist(np.log10(b["area_m2"]), bins=60, color="0.6")
    ax[0].axvline(np.log10(cfg.MIN_AREA_M2), color="r")
    ax[0].set_xlabel("log10(površina / m²)")
    ax[0].set_title(f"Površina zgrada (prag {cfg.MIN_AREA_M2:.0f} m²)")
    ax[1].hist(np.clip(b["elongation"], 1, 30), bins=60, color="0.6")
    ax[1].axvline(cfg.MAX_ELONGATION, color="r")
    ax[1].set_xlabel("elongation ratio (odsječeno na 30)")
    ax[1].set_title(f"Elongation (prag {cfg.MAX_ELONGATION:.0f})")
    _save(ctx, fig, "04_filter_zgrada.png")


def professor_metric(ctx):
    if not ctx.figures:
        return
    prof = ctx.prof
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.hist(prof.null_mean_px, bins=20, alpha=0.6, label="nulta (granica pomjerena 60-120 px)")
    ax.hist(prof.obs_mean_px, bins=20, alpha=0.6, label="izmjereno (stvarna OSM granica)")
    ax.axvline(ctx.cfg.DISTANCE_THRESHOLD_PX, color="r", ls="--", label="prag 3 px")
    ax.set_xlabel("srednja udaljenost Canny ivica od OSM granice (px)")
    ax.set_ylabel("broj prozora")
    ax.legend(fontsize=8)
    ax.set_title("Profesorova metrika: izmjereno vs nulta raspodjela")
    _save(ctx, fig, "05a_profesorova_metrika.png")


def aggregate_search(ctx):
    if not ctx.figures:
        return
    S, stack, diag = ctx.cfg.SEARCH_RADIUS_PX, ctx.stack, ctx.diag
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    im_ = ax[0].imshow(ctx.stack_map, extent=[-S - .5, S + .5, S + .5, -S - .5], cmap="viridis")
    plt.colorbar(im_, ax=ax[0], fraction=0.046)
    ax[0].plot([stack["dx"]], [stack["dy"]], "r+", ms=14)
    ax[0].set_xlabel("dx (px)")
    ax[0].set_ylabel("dy (px)")
    ax[0].set_title("Usrednjena mapa po svim zgradama")
    ax[1].hist(ctx.h_null, bins=30, color="0.6", label="nulta (nasumična mjesta)")
    ax[1].axvline(stack["peak_height"], c="r", label="izmjereni pik")
    ax[1].legend(fontsize=8)
    ax[1].set_xlabel("visina pika usrednjene mape")
    ax[1].set_title(f"Značajnost: p = {stack['p_value']:.3f}")
    ax[2].scatter(diag.peak_dx, diag.peak_dy, s=6, alpha=0.4)
    ax[2].axhline(0, c="k", lw=0.5)
    ax[2].axvline(0, c="k", lw=0.5)
    ax[2].set_xlabel("dx (px)")
    ax[2].set_ylabel("dy (px)")
    ax[2].set_title("Pikovi pojedinačnih zgrada (samo dijagnostika)")
    _save(ctx, fig, "05b_agregirano_poravnanje.png")


def exg(ctx, ex_veg, ex_bg, ex_imp):
    if not ctx.figures:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for x, lab_ in ((ex_veg, "OSM vegetacija"), (ex_bg, "OSM background"), (ex_imp, "zgrade+putevi (referenca)")):
        ax.hist(x, bins=80, range=(-0.3, 0.5), alpha=0.5, density=True, label=lab_)
    ax.axvline(ctx.exg_thr, c="r", ls="--")
    ax.set_xlabel("ExG")
    ax.legend(fontsize=8)
    ax.set_title("ExG po klasama i izvedeni prag")
    _save(ctx, fig, "06a_exg.png")


def mask_examples(ctx):
    if not ctx.figures:
        return
    from src.data.rasterize import build_tile

    colors = ctx.cfg.CLASS_COLORS
    demo = ctx.align_windows[:4]
    fig, axs = plt.subplots(len(demo), 3, figsize=(10, 3.3 * len(demo)))
    axs = np.atleast_2d(axs)
    with rasterio.open(ctx.ortho_path) as src:
        for r_, (i, j) in enumerate(demo):
            rgb, msk, _, _ = build_tile(ctx, src, i, j)
            axs[r_, 0].imshow(rgb)
            axs[r_, 1].imshow(colorize(msk, colors))
            axs[r_, 2].imshow(rgb)
            axs[r_, 2].imshow(colorize(msk, colors), alpha=0.45)
            axs[r_, 0].set_ylabel(f"({i},{j})")
            for a in axs[r_]:
                a.set_xticks([])
                a.set_yticks([])
    axs[0, 0].set_title("RGB")
    axs[0, 1].set_title("maska (siva = ignore)")
    axs[0, 2].set_title("preklop")
    _save(ctx, fig, "06b_primjeri_maski.png", dpi=100)


def patch_overview(ctx, v0):
    if not ctx.figures:
        return
    cfg = ctx.cfg
    tot = v0[[f"px_{c}" for c in range(cfg.N_CLASSES)] + ["px_ignore"]].sum()
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].bar([cfg.CLASS_NAMES[c] for c in range(cfg.N_CLASSES)] + ["ignore"], tot.values / tot.sum() * 100,
              color=[cfg.CLASS_COLORS[c] for c in range(cfg.N_CLASSES)] + [cfg.CLASS_COLORS[IGNORE]])
    ax[0].set_ylabel("% piksela")
    ax[0].set_title("Klasni balans (svi valjani prozori)")
    ax[1].hist(v0.homogeneity, bins=40)
    ax[1].axvline(cfg.HOMOGENEOUS_FRAC, c="r")
    ax[1].set_title("Homogenost (udio dominantne klase)")
    ax[2].hist(v0.evid_ratio.dropna(), bins=40)
    ax[2].axvline(1.0, c="r")
    ax[2].set_title("evid_ratio (1 = kao nasumično mjesto)")
    _save(ctx, fig, "07_pregled_patcheva.png")


def split_map(ctx):
    if not ctx.figures:
        return
    V = ctx.V
    code_map = {"train": 0, "val": 1, "test": 2, "buffer": 3}
    Gm = np.full((ctx.n_rows, ctx.n_cols), np.nan)
    for ti_k, tj_k, s_k in zip(V.tile_i, V.tile_j, V.split):
        Gm[ti_k, tj_k] = code_map[s_k]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(Gm, cmap=ListedColormap(["#4c78a8", "#f58518", "#54a24b", "#bbbbbb"]), vmin=0, vmax=3, interpolation="nearest")
    unit = getattr(ctx, "split_unit_desc", f"H3 res {ctx.split_res}")
    ax.set_title(f"Podjela patcheva, {unit} (plavo train, narandžasto val, zeleno test, sivo buffer)", fontsize=9)
    ax.set_xlabel("kolona prozora")
    ax.set_ylabel("red prozora")
    _save(ctx, fig, "08_podjela.png")


def visual_gallery(ctx):
    if not ctx.figures:
        return
    from src.data.qc import load_patch

    colors = ctx.cfg.CLASS_COLORS
    fig, axs = plt.subplots(3, 4, figsize=(14, 10.5))
    for a, t in zip(axs.ravel(), ctx.vis.head(12).itertuples(index=False)):
        rgb, msk = load_patch(ctx, t.patch_id, t.tile_i, t.tile_j)
        a.imshow(rgb)
        a.imshow(colorize(msk, colors), alpha=0.4)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(f"{t.patch_id[-14:]}  {t.split}", fontsize=8)
    fig.suptitle("Maska kao transparentni overlay na ortofotu (12 od 50 uzorkovanih patcheva)")
    _save(ctx, fig, "09_vizuelna_provjera.png", dpi=90)


def qc_threshold(ctx, train_b):
    if not ctx.figures:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist(train_b.evid_ratio, bins=40, color="0.6")
    ax.axvline(ctx.low_evid_thr, c="r", ls="--", label=f"prag {ctx.low_evid_thr:.2f}")
    ax.axvline(1.0, c="k", lw=0.8, label="1 = nasumično mjesto")
    ax.legend()
    ax.set_xlabel("evid_ratio (train, patchevi sa zgradama)")
    ax.set_title("Dokaz o ivicama zgrada i izvedeni prag")
    _save(ctx, fig, "10_qc_prag.png")


def smoothing_examples(ctx):
    if not ctx.figures:
        return
    patch = ctx.cfg.PATCH
    ex = ctx.Q[ctx.Q.smooth_zone].head(3)
    if not len(ex):
        return
    fig, axs = plt.subplots(len(ex), 3, figsize=(12, 3.8 * len(ex)))
    axs = np.atleast_2d(axs)
    for r_, t in enumerate(ex.itertuples(index=False)):
        hard_ = np.load(ctx.dirs["masks"] / f"{t.patch_id}.npy")
        soft_ = np.load(ctx.dirs["masks_soft"] / f"{t.patch_id}.npy").astype(np.float32)
        ys_, xs_ = np.nonzero(hard_ == 1)
        cy, cx = (int(ys_.mean()), int(xs_.mean())) if len(ys_) else (patch // 2, patch // 2)
        y0, x0 = max(0, cy - 80), max(0, cx - 80)
        axs[r_, 0].imshow((hard_[y0:y0 + 160, x0:x0 + 160] == 1), cmap="gray")
        axs[r_, 0].set_title("building kanal: tvrda maska")
        axs[r_, 1].imshow(soft_[1, y0:y0 + 160, x0:x0 + 160], cmap="gray", vmin=0, vmax=1)
        axs[r_, 1].set_title("building kanal: σ = 2 px")
        row_i = min(y0 + 80, patch - 1)
        axs[r_, 2].plot((hard_[row_i, x0:x0 + 160] == 1).astype(float), label="tvrda")
        axs[r_, 2].plot(soft_[1, row_i, x0:x0 + 160], label="σ = 2")
        axs[r_, 2].legend(fontsize=8)
        axs[r_, 2].set_title("profil duž jednog reda")
        for a in axs[r_, :2]:
            a.set_xticks([])
            a.set_yticks([])
    _save(ctx, fig, "11_smoothing.png", dpi=100)


def group_examples(ctx, name, sub, pick):
    if not ctx.figures:
        return
    from src.data.qc import load_patch

    colors = ctx.cfg.CLASS_COLORS
    fig, axs = plt.subplots(len(pick), 3, figsize=(9, 3 * len(pick)))
    axs = np.atleast_2d(axs)
    for r_, t in enumerate(pick.itertuples(index=False)):
        rgb, msk = load_patch(ctx, t.patch_id, t.tile_i, t.tile_j)
        axs[r_, 0].imshow(rgb)
        axs[r_, 1].imshow(colorize(msk, colors))
        axs[r_, 2].imshow(rgb)
        axs[r_, 2].imshow(colorize(msk, colors), alpha=0.45)
        axs[r_, 0].set_ylabel(f"{t.patch_id[-14:]}\n{t.split}", fontsize=7)
        for a in axs[r_]:
            a.set_xticks([])
            a.set_yticks([])
    axs[0, 0].set_title("RGB")
    axs[0, 1].set_title("maska (siva = ignore)")
    axs[0, 2].set_title("preklop")
    fig.suptitle(f"Grupa: {name} ({len(sub)} patcheva; primjera: {len(pick)})", y=1.0)
    _save(ctx, fig, f"12c_grupa_{name}.png", dpi=75)
