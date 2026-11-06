"""Korak align: provjera poravnanja OSM-a i ortofota, odluka o korekciji i tolerancije.

Konvencija: pomak (dx, dy) u pikselima je vektor kojim treba POMJERITI OSM poligon (dx udesno, dy NADOLJE) da bi
njegova kontura pala na ivice u slici. U mapi: istok += dx*RES, sjever -= dy*RES (red raste prema jugu).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import windows as rwin
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy import ndimage as ndi
from shapely import affinity
from shapely.geometry import box
from tqdm import tqdm

from src.data import plots
from src.provenance import write_json


# ---- funkcije slike -----------------------------------------------------------------------------------------------
def read_rgb(src, row0, col0, h, w):
    return np.moveaxis(src.read([1, 2, 3], window=Window(col0, row0, w, h)), 0, -1)


def to_gray(rgb):
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def canny(gray, low, high, sigma):
    # Canny u numpy/scipy: Gauss, Sobel, nemaksimalno potiskivanje, histerezis.
    # Pragovi se odnose na nenormalizovan Sobel nad uint8 slikom, kao u OpenCV-u.
    g = ndi.gaussian_filter(gray.astype(np.float32), sigma)
    gx, gy = ndi.sobel(g, axis=1), ndi.sobel(g, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    q = (((ang + 22.5) // 45).astype(int)) % 4          # 0: ~0°, 1: 45°, 2: 90°, 3: 135° (smjer gradijenta)
    H, W = mag.shape
    p = np.pad(mag, 1, mode="edge")

    def sh(dy, dx):
        return p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]

    n1 = np.select([q == 0, q == 1, q == 2, q == 3], [sh(0, -1), sh(-1, -1), sh(-1, 0), sh(-1, 1)])
    n2 = np.select([q == 0, q == 1, q == 2, q == 3], [sh(0, 1), sh(1, 1), sh(1, 0), sh(1, -1)])
    nms = (mag >= n1) & (mag >= n2)
    strong = nms & (mag >= high)
    weak = nms & (mag >= low)
    lab, _ = ndi.label(weak, structure=np.ones((3, 3)))
    keep = np.unique(lab[strong])
    keep = keep[keep > 0]
    return np.isin(lab, keep)


def gradient_norm(rgb, sigma=1.0):
    # normalizovan intenzitet gradijenta (dijeljen 95. percentilom prozora), uporediv između prozora
    g = ndi.gaussian_filter(to_gray(rgb), sigma)
    mag = np.hypot(ndi.sobel(g, axis=1), ndi.sobel(g, axis=0))
    return np.minimum(mag / (np.percentile(mag, 95) + 1e-6), 3.0).astype(np.float32)


def shift_mask(m, dx, dy):
    # pomjeranje binarne maske za cijeli broj piksela (dx desno, dy dolje), nule na praznim mjestima
    out = np.zeros_like(m)
    H, W = m.shape
    ys0, ys1, xs0, xs1 = max(0, dy), min(H, H + dy), max(0, dx), min(W, W + dx)
    if ys1 > ys0 and xs1 > xs0:
        out[ys0:ys1, xs0:xs1] = m[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def window_of(ctx, i, j):
    # prozor sa marginom oko patcha (i, j)
    patch, margin = ctx.cfg.PATCH, ctx.cfg.ALIGN_MARGIN_PX
    row0, col0 = max(0, i * patch - margin), max(0, j * patch - margin)
    row1, col1 = min(ctx.height, (i + 1) * patch + margin), min(ctx.width, (j + 1) * patch + margin)
    return Window(col0, row0, col1 - col0, row1 - row0)


# ---- izbor prozora ------------------------------------------------------------------------------------------------
def select_windows(ctx):
    cfg = ctx.cfg
    all_tiles = [(i, j) for i in range(ctx.n_rows) for j in range(ctx.n_cols)]
    bc = ctx.layers["buildings"].geometry.centroid
    b_tile_i = np.floor((ctx.transform.f - bc.y.values) / ctx.res / cfg.PATCH).astype(int)
    b_tile_j = np.floor((bc.x.values - ctx.transform.c) / ctx.res / cfg.PATCH).astype(int)
    if cfg.DEBUG_MAX_TILES:
        # probni režim: povezan dio scene oko medijane zgrada (da H3 i split imaju smisla)
        ci_, cj_ = int(np.median(b_tile_i)), int(np.median(b_tile_j))
        ctx.active_tiles = sorted(sorted(all_tiles, key=lambda t: ((t[0] - ci_) ** 2 + (t[1] - cj_) ** 2, t))[:cfg.DEBUG_MAX_TILES])
    else:
        ctx.active_tiles = all_tiles
    active_set = set(ctx.active_tiles)

    # prozori za provjeru poravnanja: slučajno, fiksni seed, samo prozori sa zgradama
    elig = ctx.layers["buildings"]["area_m2"].values >= cfg.ALIGN_MIN_AREA_M2
    cnt = pd.Series(list(zip(b_tile_i[elig], b_tile_j[elig]))).value_counts()
    cand_tiles = sorted([t for t, c in cnt.items() if c >= 3 and t in active_set])
    rng_sel = np.random.default_rng(cfg.SEED + 2)
    n_sel = min(cfg.ALIGN_TILES, len(cand_tiles))
    ctx.align_windows = [cand_tiles[k] for k in rng_sel.permutation(len(cand_tiles))[:n_sel]]
    ctx.prof_windows = ctx.align_windows[:min(cfg.PROF_TILES, len(ctx.align_windows))]
    assert len(ctx.align_windows) >= 1, "nema prozora sa zgradama za provjeru poravnanja"


# ---- profesorova metrika uz nultu raspodjelu ------------------------------------------------------------------------
def building_boundary_raster(geoms, tr, shape):
    shapes = [(g.boundary, 1) for g in geoms if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros(shape, bool)
    return rasterize(shapes, out_shape=shape, transform=tr, fill=0, all_touched=True, dtype="uint8").astype(bool)


def prof_metric(edges, boundary, buffer_px):
    # srednja udaljenost Canny piksela (unutar pojasa) do najbliže OSM granice
    d = ndi.distance_transform_edt(~boundary)
    loc = edges & (d <= buffer_px)
    return float(d[loc].mean()) if loc.any() else np.nan


def professor_metric(ctx):
    cfg = ctx.cfg
    rows = []
    rng_p = np.random.default_rng(cfg.SEED + 3)
    buildings = ctx.layers["buildings"]
    with rasterio.open(ctx.ortho_path) as src:
        for (i, j) in tqdm(ctx.prof_windows, desc="profesorova metrika"):
            win = window_of(ctx, i, j)
            rgb = read_rgb(src, int(win.row_off), int(win.col_off), int(win.height), int(win.width))
            tr_w = rwin.transform(win, ctx.transform)
            bbox_w = box(*rwin.bounds(win, ctx.transform))
            sub = buildings.iloc[buildings.sindex.query(bbox_w, predicate="intersects")]
            bnd = building_boundary_raster(sub.geometry, tr_w, rgb.shape[:2])
            if not bnd.any():
                continue
            edges = canny(to_gray(rgb), cfg.CANNY_LOW, cfg.CANNY_HIGH, cfg.CANNY_SIGMA)
            obs = prof_metric(edges, bnd, cfg.PROF_BUFFER_PX)
            nulls = []
            for _ in range(10):
                a, m = rng_p.uniform(0, 2 * np.pi), rng_p.uniform(60, 120)
                nulls.append(prof_metric(edges, shift_mask(bnd, int(round(m * np.cos(a))), int(round(m * np.sin(a)))), cfg.PROF_BUFFER_PX))
            rows.append(dict(tile=f"{i}_{j}", n_buildings=len(sub), obs_mean_px=obs, null_mean_px=float(np.nanmean(nulls)),
                             null_p05=float(np.nanpercentile(nulls, 5)), n_edges=int(edges.sum())))
    prof = pd.DataFrame(rows)
    prof["razlika_obs_minus_null"] = prof["obs_mean_px"] - prof["null_mean_px"]
    prof.to_csv(ctx.dirs["alignment"] / "professor_metric_vs_null.csv", index=False)
    ctx.manifest.register(ctx.dirs["alignment"] / "professor_metric_vs_null.csv")
    ctx.prof = prof
    ctx.prof_summary = {
        "n_windows": int(len(prof)), "obs_median_px": float(prof.obs_mean_px.median()), "null_median_px": float(prof.null_mean_px.median()),
        "share_windows_obs_le_3px": float((prof.obs_mean_px <= cfg.DISTANCE_THRESHOLD_PX).mean()),
        "share_windows_obs_below_null_p05": float((prof.obs_mean_px < prof.null_p05).mean())}
    plots.professor_metric(ctx)


# ---- agregirana pretraga pomaka (zajedničko za stvarne i sintetičke podatke) ------------------------------------------
def building_points(geom_pix, max_pts=200):
    # tačke duž vanjske konture zgrade (u pikselnim koordinatama prozora), razmak ≈ 2 px
    ring = geom_pix.exterior
    n = int(min(max(ring.length / 2.0, 12), max_pts))
    d = np.linspace(0, ring.length, n, endpoint=False)
    return shapely.get_coordinates(shapely.line_interpolate_point(ring, d))


def score_map(Gn, pts, S):
    # srednji gradijent duž konture za sve pomake (dy, dx) u [-S, S]; matrica (2S+1, 2S+1) indeksirana [dy, dx]
    s = np.arange(-S, S + 1)
    px, py = np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)
    ys = np.clip(py[:, None, None] + s[None, :, None], 0, Gn.shape[0] - 1)
    xs = np.clip(px[:, None, None] + s[None, None, :], 0, Gn.shape[1] - 1)
    return Gn[ys, xs].mean(axis=0)


def robust_z(sm):
    # normalizacija mape: (S - medijana) / (1.4826 * MAD); mape različitih zgrada postaju uporedive
    med = np.median(sm)
    mad = np.median(np.abs(sm - med)) * 1.4826 + 1e-9
    return ((sm - med) / mad).astype(np.float32)


def random_translation(rng, bounds, w, h, S, min_dist=40.0):
    # nasumičan pomak oblika unutar prozora, tako da pretraga ±S i dalje stane; najmanje min_dist px od stvarnog položaja
    x0, y0, x1, y1 = bounds
    lo_x, hi_x, lo_y, hi_y = S + 1 - x0, w - S - 2 - x1, S + 1 - y0, h - S - 2 - y1
    if hi_x <= lo_x or hi_y <= lo_y:
        return None
    for _ in range(30):
        t = (rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y))
        if np.hypot(*t) >= min_dist:
            return t
    return None


def maps_for_polygon(Gn, gp, rng, S, n_null):
    # vraća (z-mapa stvarnog položaja, niz nultih z-mapa) ili None ako zgrada ne stane u prozor
    h, w = Gn.shape
    x0, y0, x1, y1 = gp.bounds
    if x0 < S + 1 or y0 < S + 1 or x1 > w - S - 2 or y1 > h - S - 2:
        return None
    pts = building_points(gp)
    z = robust_z(score_map(Gn, pts, S))
    nulls = []
    for _ in range(n_null):
        t = random_translation(rng, gp.bounds, w, h, S)
        if t is None:
            return None
        nulls.append(robust_z(score_map(Gn, pts + np.array(t), S)))
    return z, np.stack(nulls)


def stack_peak(Z, S):
    # usrednjena mapa, blago zaglađena, pa pik; vraća (rječnik, zaglađena mapa)
    sm = ndi.gaussian_filter(np.mean(Z, axis=0), 1.0)
    iy, ix = np.unravel_index(np.argmax(sm), sm.shape)
    return dict(dx=int(ix - S), dy=int(iy - S), height=float(sm[iy, ix]), at_limit=bool(abs(ix - S) == S or abs(iy - S) == S)), sm


def null_peak_heights(NU, R, rng):
    # NU: (N, n_null, K, K). Replika: za svaku zgradu nasumično jedna nulta mapa, pa usrednjavanje i visina pika.
    N, n_null = NU.shape[:2]
    out = np.empty(R)
    for r_ in range(R):
        idx = rng.integers(0, n_null, N)
        out[r_] = ndi.gaussian_filter(NU[np.arange(N), idx].mean(axis=0), 1.0).max()
    return out


def stack_summary(Z, NU, rng, S, R, B):
    pk, sm = stack_peak(Z, S)
    H0 = null_peak_heights(NU, R, rng)
    p = (1 + int((H0 >= pk["height"]).sum())) / (R + 1)
    boots = np.array([(lambda b: (b["dx"], b["dy"]))(stack_peak(Z[rng.integers(0, len(Z), len(Z))], S)[0]) for _ in range(B)])
    ci_dx, ci_dy = np.percentile(boots[:, 0], [2.5, 97.5]), np.percentile(boots[:, 1], [2.5, 97.5])
    out = dict(n_buildings=int(len(Z)), dx=pk["dx"], dy=pk["dy"], peak_height=pk["height"], at_limit=pk["at_limit"],
               p_value=p, null_peak_q95=float(np.percentile(H0, 95)), ci95_dx=ci_dx.tolist(), ci95_dy=ci_dy.tolist(),
               ci_width_dx=float(ci_dx[1] - ci_dx[0]), ci_width_dy=float(ci_dy[1] - ci_dy[0]))
    return out, sm, H0


def is_detected(s, cfg):
    # kriterijum: značajan pik, nije na granici pretrage i lokalizovan (95% interval <= MAX_CI_WIDTH_PX po osi)
    return bool(s["p_value"] < cfg.STACK_P_ALPHA and not s["at_limit"] and max(s["ci_width_dx"], s["ci_width_dy"]) <= cfg.MAX_CI_WIDTH_PX)


def collect_maps(ctx, bld, windows, extra=(0.0, 0.0), seed_off=4, desc="score mape"):
    # za svaki prozor i svaku dovoljno veliku zgradu: z-mapa i nulte mape; svaka zgrada se računa jednom
    cfg = ctx.cfg
    rng = np.random.default_rng(cfg.SEED + seed_off)
    recs, seen = [], set()
    with rasterio.open(ctx.ortho_path) as src:
        for (i, j) in tqdm(windows, desc=desc):
            win = window_of(ctx, i, j)
            row0, col0, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
            Gn = gradient_norm(read_rgb(src, row0, col0, h, w))
            inv = ~rwin.transform(win, ctx.transform)
            sub = bld.iloc[bld.sindex.query(box(*rwin.bounds(win, ctx.transform)), predicate="intersects")]
            for _, rb in sub.iterrows():
                if rb["area_m2"] < cfg.ALIGN_MIN_AREA_M2 or rb["id"] in seen:
                    continue
                gp = affinity.affine_transform(rb.geometry, [inv.a, inv.b, inv.d, inv.e, inv.c, inv.f])
                if extra != (0.0, 0.0):
                    gp = affinity.translate(gp, extra[0], extra[1])
                out = maps_for_polygon(Gn, gp, rng, cfg.SEARCH_RADIUS_PX, cfg.N_NULL_PER_BUILDING)
                if out is None:
                    continue
                seen.add(rb["id"])
                c_ = rb.geometry.centroid
                recs.append(dict(osm_id=rb["id"], tile=f"{i}_{j}", ti=i, tj=j, area_m2=float(rb["area_m2"]), x=c_.x, y=c_.y, zmap=out[0], nulls=out[1]))
    return recs


# ---- sintetička validacija (uvijek se izvršava) -----------------------------------------------------------------------
def synthetic_scene(rng, n_side=6, cell=220):
    N = n_side * cell
    img = 100.0 + ndi.gaussian_filter(rng.normal(0, 1, (N, N)), 10) * 40           # niskofrekventna pozadina
    rects = []
    for a in range(n_side):
        for b_ in range(n_side):
            w_, h_ = rng.integers(50, 91, 2)
            x0 = b_ * cell + 50 + int(rng.integers(0, cell - 100 - w_ + 1))
            y0 = a * cell + 50 + int(rng.integers(0, cell - 100 - h_ + 1))
            img[y0:y0 + h_, x0:x0 + w_] += rng.choice([-1, 1]) * rng.uniform(40, 70)
            rects.append((x0, y0, x0 + w_, y0 + h_))
    for _ in range(40):                                                              # objekti-smetnje bez poligona
        w_, h_ = rng.integers(20, 60, 2)
        x0, y0 = rng.integers(10, N - 70, 2)
        img[y0:y0 + h_, x0:x0 + w_] += rng.choice([-1, 1]) * rng.uniform(20, 45)
    img += rng.normal(0, 3, img.shape)
    rgb = np.repeat(np.clip(img, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    return rgb, rects


def synthetic_validation(ctx):
    cfg = ctx.cfg
    S = cfg.SEARCH_RADIUS_PX
    rows = []
    rng_syn = np.random.default_rng(cfg.SEED + 20)
    sx0, sy0 = 7.0, -5.0                     # poligoni su translirani za (+7, -5) px, pa je tražena korekcija (-7, +5)
    scenarios = {"pomak, bez raspršenja": (sx0, sy0, 0.0), "pomak, raspršenje 3 px": (sx0, sy0, 3.0),
                 "pomak, raspršenje 6 px": (sx0, sy0, 6.0), "bez pomaka, raspršenje 6 px": (0.0, 0.0, 6.0)}
    for label_, (sx, sy, jit) in scenarios.items():
        rgb_s, rects = synthetic_scene(np.random.default_rng(cfg.SEED + 21))
        Gn_s = gradient_norm(rgb_s)
        recs_s = []
        for (x0, y0, x1, y1) in rects:
            gp = affinity.translate(box(x0, y0, x1, y1), sx + rng_syn.normal(0, jit), sy + rng_syn.normal(0, jit))
            out = maps_for_polygon(Gn_s, gp, rng_syn, S, cfg.N_NULL_PER_BUILDING)
            if out is not None:
                recs_s.append(out)
        Zs, NUs = np.stack([r_[0] for r_ in recs_s]), np.stack([r_[1] for r_ in recs_s])
        s_, _, _ = stack_summary(Zs, NUs, rng_syn, S, R=200, B=200)
        rows.append(dict(scenarij=label_, zgrada=s_["n_buildings"], ocekivano=f"({-sx:+.0f}, {-sy:+.0f})", nadjeno=f"({s_['dx']:+d}, {s_['dy']:+d})",
                         p_vrijednost=round(s_["p_value"], 4), ci95_dx=[round(v, 1) for v in s_["ci95_dx"]], ci95_dy=[round(v, 1) for v in s_["ci95_dy"]]))
        # dozvoljeno odstupanje: 1.5 px + 2.5 standardne greške srednjeg raspršenja (jit / sqrt(N))
        tol = 1.5 + 2.5 * jit / np.sqrt(len(recs_s))
        if sx != 0:
            assert abs(s_["dx"] - (-sx)) <= tol and abs(s_["dy"] - (-sy)) <= tol, f"sintetički test pao ({label_}): {s_['dx']}, {s_['dy']} (tol {tol:.1f})"
            assert s_["p_value"] < cfg.STACK_P_ALPHA, f"sintetički pomak nije značajan ({label_}): p = {s_['p_value']}"
        else:
            assert abs(s_["dx"]) <= tol and abs(s_["dy"]) <= tol, f"metoda 'nalazi' pomak tamo gdje ga nema: {s_['dx']}, {s_['dy']} (tol {tol:.1f})"
    syn = pd.DataFrame(rows)
    syn.to_csv(ctx.dirs["alignment"] / "synthetic_validation.csv", index=False)
    ctx.manifest.register(ctx.dirs["alignment"] / "synthetic_validation.csv")
    ctx.tables["synthetic_validation"] = syn


# ---- stvarni podaci ---------------------------------------------------------------------------------------------------
def aggregate_search(ctx):
    cfg = ctx.cfg
    S = cfg.SEARCH_RADIUS_PX
    ctx.recs = collect_maps(ctx, ctx.layers["buildings"], ctx.align_windows)
    assert len(ctx.recs) >= 20, f"premalo zgrada za agregiranu pretragu: {len(ctx.recs)}"
    Z_all, NU_all = np.stack([r_["zmap"] for r_ in ctx.recs]), np.stack([r_["nulls"] for r_ in ctx.recs])
    rng_a = np.random.default_rng(cfg.SEED + 22)
    ctx.stack, ctx.stack_map, ctx.h_null = stack_summary(Z_all, NU_all, rng_a, S, cfg.N_NULL_REPS, cfg.N_BOOT_LOC)
    ctx.stack_detected = is_detected(ctx.stack, cfg)

    # dijagnostika po zgradi (ne koristi se za odluke)
    diag = []
    for r_ in ctx.recs:
        sm_ = ndi.gaussian_filter(r_["zmap"], 1.0)
        iy, ix = np.unravel_index(np.argmax(sm_), sm_.shape)
        diag.append(dict(osm_id=r_["osm_id"], tile=r_["tile"], area_m2=r_["area_m2"], peak_dx=int(ix - S), peak_dy=int(iy - S),
                         peak_z=float(sm_[iy, ix]), at_limit=bool(abs(ix - S) == S or abs(iy - S) == S)))
    ctx.diag = pd.DataFrame(diag)
    ctx.diag.to_csv(ctx.dirs["alignment"] / "alignment_per_building.csv", index=False)
    ctx.manifest.register(ctx.dirs["alignment"] / "alignment_per_building.csv", "dijagnostika; nije osnov odluke")

    # homogenost po četvrtinama scene
    ti_all, tj_all = np.array([r_["ti"] for r_ in ctx.recs]), np.array([r_["tj"] for r_ in ctx.recs])
    mi, mj = np.median(ti_all), np.median(tj_all)
    quad_rows = []
    for name_, sel in {"sjeverozapad": (ti_all < mi) & (tj_all < mj), "sjeveroistok": (ti_all < mi) & (tj_all >= mj),
                       "jugozapad": (ti_all >= mi) & (tj_all < mj), "jugoistok": (ti_all >= mi) & (tj_all >= mj)}.items():
        if sel.sum() >= 30:
            q_, _, _ = stack_summary(Z_all[sel], NU_all[sel], rng_a, S, R=200, B=200)
            quad_rows.append(dict(četvrtina=name_, zgrada=q_["n_buildings"], dx=q_["dx"], dy=q_["dy"], p_vrijednost=round(q_["p_value"], 4),
                                  ci95_dx=np.round(q_["ci95_dx"], 1).tolist(), ci95_dy=np.round(q_["ci95_dy"], 1).tolist()))
    ctx.quad = pd.DataFrame(quad_rows)
    ctx.quad_consistent = None
    if len(ctx.quad) >= 2:
        spread = float(max(ctx.quad.dx.max() - ctx.quad.dx.min(), ctx.quad.dy.max() - ctx.quad.dy.min()))
        ctx.quad_consistent = bool(spread <= 3)
    plots.aggregate_search(ctx)


def _manual_measurements(ctx):
    # ručno mjerenje pomaka (QGIS), ako postoji i ima dovoljno redova
    cfg = ctx.cfg
    path = ctx.dirs["alignment"] / "qgis_offset_measurements.csv"
    rng_b2 = np.random.default_rng(cfg.SEED + 24)
    if not path.exists():
        return None
    md_ = pd.read_csv(path)
    md_ = md_.assign(dx_px=pd.to_numeric(md_["dx_px"], errors="coerce"), dy_px=pd.to_numeric(md_["dy_px"], errors="coerce")).dropna(subset=["dx_px", "dy_px"])
    if len(md_) < cfg.MIN_MANUAL:
        print(f"ručno mjerenje ima samo {len(md_)} valjanih redova (< {cfg.MIN_MANUAL}); ne koristi se")
        return None
    mdx, mdy = float(md_.dx_px.median()), float(md_.dy_px.median())
    idx_ = rng_b2.integers(0, len(md_), size=(cfg.N_BOOT, len(md_)))
    cx_ = np.percentile(np.median(md_.dx_px.values[idx_], axis=1), [2.5, 97.5])
    cy_ = np.percentile(np.median(md_.dy_px.values[idx_], axis=1), [2.5, 97.5])
    res_ = np.hypot(md_.dx_px - mdx, md_.dy_px - mdy)
    return dict(n=int(len(md_)), dx=mdx, dy=mdy, ci95_dx=cx_.tolist(), ci95_dy=cy_.tolist(),
                significant=bool((cx_[0] > 0 or cx_[1] < 0 or cy_[0] > 0 or cy_[1] < 0) and np.hypot(mdx, mdy) >= cfg.MIN_SHIFT_PX),
                resid_p50=float(np.percentile(res_, 50)), resid_p75=float(np.percentile(res_, 75)), resid_p90=float(np.percentile(res_, 90)),
                share_resid_le_3px=float((res_ <= cfg.DISTANCE_THRESHOLD_PX).mean()))


def decide_and_apply(ctx):
    cfg = ctx.cfg
    m = ctx.manifest
    # šablon za ručno mjerenje (~50 nasumičnih zgrada >= 100 m²)
    rng_m = np.random.default_rng(cfg.SEED + 23)
    big = [r_ for r_ in ctx.recs if r_["area_m2"] >= 100.0]
    pick = [big[k] for k in rng_m.permutation(len(big))[:50]]
    tm = pd.DataFrame([dict(osm_id=r_["osm_id"], tile=r_["tile"], x=round(r_["x"], 2), y=round(r_["y"], 2),
                            lon=round(ctx.to4326.transform(r_["x"], r_["y"])[0], 7), lat=round(ctx.to4326.transform(r_["x"], r_["y"])[1], 7),
                            area_m2=round(r_["area_m2"], 1), dx_px="", dy_px="", element="", note="") for r_ in pick])
    tm.to_csv(ctx.dirs["alignment"] / "qgis_offset_measurements_template.csv", index=False)
    m.register(ctx.dirs["alignment"] / "qgis_offset_measurements_template.csv", "šablon za ručno mjerenje pomaka")

    ctx.manual = manual = _manual_measurements(ctx)
    stack, detected, consistent = ctx.stack, ctx.stack_detected, ctx.quad_consistent

    # odluka po unaprijed zadatom pravilu
    applied_dx = applied_dy = 0.0
    shift_source, decision_note = "nije primijenjen", ""
    if manual is not None:
        if manual["significant"]:
            applied_dx, applied_dy, shift_source = manual["dx"], manual["dy"], "ručno mjerenje (QGIS)"
            decision_note = "ručno mjerenje: interval pouzdanosti isključuje 0 i pomak >= MIN_SHIFT_PX"
        else:
            decision_note = "ručno mjerenje: pomak nije značajan (interval sadrži 0 ili je < MIN_SHIFT_PX); korekcija se ne primjenjuje"
    elif detected and consistent is not False and np.hypot(stack["dx"], stack["dy"]) >= cfg.MIN_SHIFT_PX:
        applied_dx, applied_dy, shift_source = float(stack["dx"]), float(stack["dy"]), "agregirana pretraga"
        decision_note = "agregirani pik značajan, lokalizovan i konzistentan po četvrtinama"
    elif detected:
        decision_note = "pik detektovan, ali se četvrtine ne slažu ili je |pomak| < MIN_SHIFT_PX; korekcija se ne primjenjuje"
    else:
        decision_note = ("agregirana pretraga nije detektovala zajednički pomak; to NIJE dokaz da pomaka nema "
                         "(pojedinačna odstupanja su ispod osjetljivosti metode ili nisu translaciona)")
    ctx.shift_applied = bool(applied_dx != 0.0 or applied_dy != 0.0)

    # tolerancije
    if manual is not None:
        tau_measured, tau_source = float(manual["resid_p90"]), f"P90 reziduala ručnog mjerenja ({manual['n']} zgrada)"
    else:
        tau_measured, tau_source = None, "nije izmjerena: nema referentnog ručnog mjerenja; koristi se mreža tolerancija"
    grid = list(cfg.TOLERANCE_GRID_PX)
    ctx.tolerances = {
        "tolerance_grid_px": grid, "tolerance_grid_m": [t * ctx.res for t in grid],
        "tau_measured_px": tau_measured, "tau_source": tau_source, "professor_threshold_px": cfg.DISTANCE_THRESHOLD_PX,
        "shift_applied_px": [applied_dx, applied_dy], "shift_applied_m_east_north": [applied_dx * ctx.res, -applied_dy * ctx.res],
        "shift_source": shift_source, "decision_note": decision_note, "stack": stack, "stack_detected": detected,
        "quadrants_consistent": consistent, "manual": manual, "professor_metric": ctx.prof_summary,
        "limitations": ["Pojedinačno odstupanje zgrade se automatski ne može pouzdano odrediti (pikovi pojedinačnih zgrada su raspršeni).",
                        "Odsustvo detektovanog zajedničkog pomaka nije dokaz da je pomak nula.",
                        "Vremenski offset (zgrada dodata ili srušena) nije mjerljiv bez nezavisne reference.",
                        "Razlika krov/otisak na tlu u ortofotu nije odvojiva od pomaka OSM-a."]}
    write_json(ctx.tolerances, ctx.dirs["alignment"] / "tolerances.json")
    m.register(ctx.dirs["alignment"] / "tolerances.json")
    write_json({"professor_metric": ctx.prof_summary, "stack": stack, "quadrants": ctx.quad.to_dict(orient="records"), "manual": manual, "decision": decision_note,
                "shift_applied_px": [applied_dx, applied_dy], "shift_source": shift_source}, ctx.dirs["alignment"] / "alignment_summary.json")
    m.register(ctx.dirs["alignment"] / "alignment_summary.json")
    m.data["derived"]["tolerances"] = ctx.tolerances
    m.save()

    # primjena korekcije i provjera
    if ctx.shift_applied:
        xoff, yoff = applied_dx * ctx.res, -applied_dy * ctx.res          # piksel dole (+dy) znači jug (-y u mapi)
        for k in ctx.layers:
            ctx.layers[k]["geometry"] = ctx.layers[k].geometry.translate(xoff=xoff, yoff=yoff)
            ctx.layers[k] = ctx.layers[k].set_geometry("geometry")
        recs2 = collect_maps(ctx, ctx.layers["buildings"], ctx.align_windows[:min(cfg.ALIGN_VERIFY_TILES, len(ctx.align_windows))], seed_off=7, desc="provjera poslije korekcije")
        if len(recs2) >= 20:
            pk2, _ = stack_peak(np.stack([r_["zmap"] for r_ in recs2]), cfg.SEARCH_RADIUS_PX)
            if shift_source == "agregirana pretraga":
                assert np.hypot(pk2["dx"], pk2["dy"]) < np.hypot(stack["dx"], stack["dy"]), "korekcija nije smanjila agregirani pomak"

    # konačni slojevi (poslije eventualne korekcije) na disk
    for k, g in ctx.layers.items():
        p = ctx.dirs["layers"] / f"{k}.geojson"
        g.to_file(p, driver="GeoJSON")
        m.register(p, "konačni sloj poslije čišćenja i korekcije")
    m.save()


def run(ctx):
    select_windows(ctx)
    professor_metric(ctx)
    synthetic_validation(ctx)
    aggregate_search(ctx)
    decide_and_apply(ctx)
