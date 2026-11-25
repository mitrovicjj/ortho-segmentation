"""Korak split: prostorna podjela po H3 jedinicama, zaštitni prsten, dokaz bez curenja i zamrzavanje.

Podjela se radi odmah poslije generisanja prozora, prije QC-a i zaglađivanja. Nikakav model ne učestvuje u odluci.
v2 koristi H3 ćelije (res 9 ili 8) kao jedinice. v3 koristi grupe susjednih res 9 ćelija, dodatno obilježje (ivica
vode), najmanji broj stvarnih jedinica u val i test, lokalnu popravku i zabranu da v2 val patchevi uđu u test.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from src.data import plots
from src.data.patches import make_patch_id
from src.provenance import sha256_file

SPLIT_NAMES = ["train", "val", "test"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EFFECTIVE_UNIT_PATCHES = 15          # jedinica se broji kao stvarna ako u skupu ima bar 15 patcheva poslije prstena


def kmeans_cell_groups(cell_xy, k, seed, iters=50):
    # kompaktne grupe ćelija: k-means (Lloyd) na centrima ćelija u koordinatama mreže; vraća oznaku grupe po ćeliji
    rng = np.random.default_rng(seed)
    cent = cell_xy[rng.choice(len(cell_xy), k, replace=False)].astype(float).copy()
    lab = np.zeros(len(cell_xy), int)
    for _ in range(iters):
        lab = ((cell_xy[:, None] - cent[None]) ** 2).sum(2).argmin(1)
        for j in range(k):
            if (lab == j).any():
                cent[j] = cell_xy[lab == j].mean(0)
    return lab


def shift_grid(G, dy, dx, fill=-1):
    out = np.full_like(G, fill)
    H_, W_ = G.shape
    ys0, ys1, xs0, xs1 = max(0, dy), min(H_, H_ + dy), max(0, dx), min(W_, W_ + dx)
    if ys1 > ys0 and xs1 > xs0:
        out[ys0:ys1, xs0:xs1] = G[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def buffer_flags(st, ti, tj, n_rows, n_cols, buffer_tiles):
    # tile je u prstenu ako u okolini (Čebiševljevo rastojanje <= buffer_tiles) postoji tile drugog skupa
    G = np.full((n_rows, n_cols), -1, int)
    G[ti, tj] = st
    flag = np.zeros_like(G, bool)
    for dy in range(-buffer_tiles, buffer_tiles + 1):
        for dx in range(-buffer_tiles, buffer_tiles + 1):
            if dy == 0 and dx == 0:
                continue
            S2 = shift_grid(G, dy, dx)
            flag |= (S2 != -1) & (G != -1) & (S2 != G)
    return flag[ti, tj]


class SplitSearch:
    """Pretraga dodjele jedinica skupovima po ocjeni: odstupanje obilježja, veličina skupova i udio prstena."""

    def __init__(self, ctx, V, not_test=None):
        cfg = ctx.cfg
        self.cfg, self.V = cfg, V
        self.n_rows, self.n_cols = ctx.n_rows, ctx.n_cols
        self.cls_px = V[[f"px_{c}" for c in range(cfg.N_CLASSES)]].values.astype(float)
        self.has_b = (V["px_1"] >= cfg.MIN_BUILDING_PX_FOR_QC).to_numpy(float)
        self.homog = (V["homogeneity"] >= cfg.HOMOGENEOUS_FRAC).to_numpy(float)
        self.ti, self.tj = V.tile_i.to_numpy(), V.tile_j.to_numpy()
        self.n_total = len(V)
        self.feat_names = [cfg.CLASS_NAMES[c] for c in range(cfg.N_CLASSES)] + ["patcheva sa zgradama", "homogenih patcheva"]
        self.water_edge = None
        if cfg.SPLIT_WATER_EDGE_FEATURE:
            water = {v: k for k, v in cfg.CLASS_NAMES.items()}["water"]
            w = self.cls_px[:, water] / np.maximum(self.cls_px.sum(1), 1)
            self.water_edge = ((w > 0.05) & (w < 0.95)).astype(float)
            self.feat_names.append("patcheva sa ivicom vode")
        self.not_test = None if not_test is None else np.asarray(not_test, bool)
        self.overall = self.feat_vec(np.ones(self.n_total, bool))

    def feat_vec(self, sel):
        # obilježja za stratifikaciju: udjeli klasa (bez ignore), udio patcheva sa zgradama i udio homogenih patcheva
        # (v3 dodaje udio patcheva sa ivicom vode)
        c = self.cls_px[sel].sum(0)
        extra = [] if self.water_edge is None else [self.water_edge[sel].mean()]
        return np.concatenate([c / c.sum(), [self.has_b[sel].mean(), self.homog[sel].mean()], extra])

    def buffer(self, st):
        return buffer_flags(st, self.ti, self.tj, self.n_rows, self.n_cols, self.cfg.BUFFER_TILES)

    def effective_units(self, st, codes, keep):
        # broj jedinica sa bar EFFECTIVE_UNIT_PATCHES patcheva u skupu, poslije prstena
        out = []
        for s in range(3):
            _, c = np.unique(codes[keep & (st == s)], return_counts=True)
            out.append(int((c >= EFFECTIVE_UNIT_PATCHES).sum()))
        return out

    def score(self, st, codes=None):
        cfg = self.cfg
        buf = self.buffer(st)
        keep = ~buf
        fr, dev = [], 0.0
        for s in range(3):
            sel = keep & (st == s)
            fr.append(sel.sum() / self.n_total)
            if sel.sum() == 0:
                return np.inf, None, buf
            dev = max(dev, float(np.abs(self.feat_vec(sel) - self.overall).max()))
        pen = 10 * max(0.0, cfg.MIN_SPLIT_FRAC - min(fr[1], fr[2])) + 10 * max(0.0, cfg.MIN_TRAIN_FRAC - fr[0])
        eff = None
        if cfg.SPLIT_MIN_EFFECTIVE_UNITS and codes is not None:
            eff = self.effective_units(st, codes, keep)
            pen += 0.5 * (max(0, cfg.SPLIT_MIN_EFFECTIVE_UNITS - eff[1]) + max(0, cfg.SPLIT_MIN_EFFECTIVE_UNITS - eff[2]))
        comp = dict(max_odstupanje=dev, kazna=pen, buffer=float(buf.mean()), train=fr[0], val=fr[1], test=fr[2])
        if eff is not None:
            comp["stvarnih_jedinica"] = dict(zip(SPLIT_NAMES, eff))
        return dev + pen + cfg.BUFFER_WEIGHT * float(buf.mean()), comp, buf

    def units_for(self, res):
        # jedinica podjele: H3 ćelija rezolucije res (res = H3_RES: ćelija patcha; manja rezolucija: roditeljska ćelija)
        ids = self.V.hex_id.to_numpy(dtype=object)
        u = ids if res == self.cfg.H3_RES else np.array([h3.cell_to_parent(h_, res) for h_ in ids], dtype=object)
        codes, uniq = pd.factorize(u)
        return codes, [str(x) for x in uniq]

    def group_units(self, k, seed):
        # jedinica podjele: grupa susjednih H3 ćelija rezolucije H3_RES (k-means na centrima ćelija)
        ids = self.V.hex_id.to_numpy(dtype=object)
        cells = pd.unique(ids)
        xy = np.array([[self.ti[ids == c].mean(), self.tj[ids == c].mean()] for c in cells])
        lab = kmeans_cell_groups(xy, min(k, len(cells)), seed)         # u probnom režimu može biti manje ćelija od k
        group_of = dict(zip(cells, lab))
        codes, uniq = pd.factorize(np.array([group_of[h_] for h_ in ids]))
        return codes, [f"grupa{int(g):02d}" for g in uniq]

    def search(self, units, K, seed, res):
        cfg = self.cfg
        r_tr, r_va = cfg.SPLIT_RATIOS["train"], cfg.SPLIT_RATIOS["val"]
        codes, uniq = units
        n_units = len(uniq)
        unit_tiles = np.bincount(codes)
        forbid = np.zeros(n_units, bool)                   # jedinice koje ne smiju u test (sadrže v2 val patcheve)
        if self.not_test is not None:
            forbid[np.unique(codes[self.not_test])] = True
        rng = np.random.default_rng(seed)
        best, n_valid = None, 0
        for _ in range(K):
            perm = rng.permutation(n_units)
            cum = np.cumsum(unit_tiles[perm]) / self.n_total
            a = np.where(cum <= r_tr, 0, np.where(cum <= r_tr + r_va, 1, 2))
            if np.bincount(a, minlength=3).min() < cfg.MIN_UNITS_PER_SPLIT:
                continue
            s_unit = np.empty(n_units, int)
            s_unit[perm] = a
            if (s_unit[forbid] == 2).any():
                continue
            st = s_unit[codes]
            sc, comp, buf = self.score(st, codes)
            if comp is None:
                continue
            n_valid += 1
            if best is None or sc < best["score"]:
                best = dict(score=sc, st=st.copy(), buf=buf.copy(), comp=comp, res=res, n_units=n_units, codes=codes, uniq=uniq, s_unit=s_unit.copy())
        if best is not None and cfg.SPLIT_LOCAL_SEARCH:
            best = self.local_search(best, codes, forbid, rng)
        return best, n_valid

    def local_search(self, best, codes, forbid, rng):
        # popravka: jedna jedinica prelazi u drugi skup ako to smanjuje ocjenu; ponavlja se dok ima poboljšanja
        cfg = self.cfg
        s_unit, improved, n_moves = best["s_unit"].copy(), True, 0
        while improved:
            improved = False
            for u in rng.permutation(len(s_unit)):
                for s in range(3):
                    if s == s_unit[u] or (s == 2 and forbid[u]):
                        continue
                    t = s_unit.copy()
                    t[u] = s
                    if np.bincount(t, minlength=3).min() < cfg.MIN_UNITS_PER_SPLIT:
                        continue
                    sc, comp, buf = self.score(t[codes], codes)
                    if comp is not None and sc < best["score"] - 1e-9:
                        s_unit, improved, n_moves = t, True, n_moves + 1
                        best = dict(best, score=sc, st=t[codes].copy(), buf=buf.copy(), comp=comp, s_unit=t.copy())
        best["local_search_moves"] = n_moves
        return best


def leakage_checks(P, patch, buffer_tiles):
    # P: tabela sa kolonama patch_id, hex_id, row, col, split; vraća rječnik rezultata
    use = P[P.split.isin(SPLIT_NAMES)].reset_index(drop=True)
    rr, cc, sp = use.row.to_numpy(), use.col.to_numpy(), use.split.to_numpy(dtype=object)
    dr, dc = np.abs(rr[:, None] - rr[None, :]), np.abs(cc[:, None] - cc[None, :])
    diff = sp[:, None] != sp[None, :]
    res = {
        "n_patches_used": int(len(use)),
        "grid_aligned": bool(((P.row % patch) == 0).all() and ((P.col % patch) == 0).all()),
        "patch_id_unique": bool(P.patch_id.is_unique),
        "row_col_unique": bool(not P.duplicated(["row", "col"]).any()),
        "pixel_overlap_pairs_any": int((((dr < patch) & (dc < patch)) & ~np.eye(len(use), dtype=bool)).sum() // 2),
        "pixel_overlap_pairs_cross_split": int((((dr < patch) & (dc < patch)) & diff).sum() // 2),
        "min_gap_px_cross_split": int((np.maximum(dr, dc)[diff] - patch).min()) if diff.any() else None,
        "required_gap_px": int(buffer_tiles * patch),
        "hexes_in_multiple_splits": int((use.groupby("hex_id").split.nunique() > 1).sum()),
    }
    res["ok"] = bool(res["grid_aligned"] and res["patch_id_unique"] and res["row_col_unique"]
                     and res["pixel_overlap_pairs_any"] == 0 and res["pixel_overlap_pairs_cross_split"] == 0
                     and (res["min_gap_px_cross_split"] is None or res["min_gap_px_cross_split"] >= res["required_gap_px"])
                     and res["hexes_in_multiple_splits"] == 0)
    return res


def split_mask_hash(P, s, masks_dir):
    h_ = hashlib.sha256()
    for pid in sorted(P[P.split == s].patch_id):
        h_.update(pid.encode())
        h_.update(np.load(masks_dir / f"{pid}.npy").tobytes())
    return h_.hexdigest()


def _buffer_neighbours(ctx, V, ST, BUF):
    # razlog i mjera za prsten: koji je skup susjed i na kojem rastojanju
    cfg = ctx.cfg
    ti, tj = V.tile_i.to_numpy(), V.tile_j.to_numpy()
    nb_split, nb_dist = [], []
    G_all = np.full((ctx.n_rows, ctx.n_cols), -1, int)
    G_all[ti, tj] = ST
    for k in np.nonzero(BUF)[0]:
        best_d, best_s = 99, ""
        for dy in range(-cfg.BUFFER_TILES, cfg.BUFFER_TILES + 1):
            for dx in range(-cfg.BUFFER_TILES, cfg.BUFFER_TILES + 1):
                y_, x_ = ti[k] + dy, tj[k] + dx
                if 0 <= y_ < ctx.n_rows and 0 <= x_ < ctx.n_cols and G_all[y_, x_] not in (-1, ST[k]):
                    d_ = max(abs(dy), abs(dx))
                    if d_ < best_d:
                        best_d, best_s = d_, SPLIT_NAMES[G_all[y_, x_]]
        nb_split.append(best_s)
        nb_dist.append(best_d)
    return nb_split, nb_dist


def _split_table(ctx, V, search):
    cfg = ctx.cfg
    rows = []
    for s in SPLIT_NAMES + ["buffer"]:
        sel = V[V.split == s]
        row_ = {"split": s, "patcheva": len(sel), "% svih": round(100 * len(sel) / len(V), 1), "H3 ćelija (res 9)": sel.hex_id.nunique(),
                "jedinica podjele": sel.split_unit.nunique(), "patcheva sa zgradama": int((sel.px_1 >= cfg.MIN_BUILDING_PX_FOR_QC).sum())}
        if s != "buffer":
            fv = search.feat_vec((V.split == s).to_numpy())
            row_.update({search.feat_names[k] + " %": round(100 * fv[k], 1) for k in range(len(search.feat_names))})
        rows.append(row_)
    return pd.DataFrame(rows)


def not_in_test_mask(cfg, V):
    # patchevi koji ne smiju u test (v3: svi v2 val patchevi, jer je v2 val korišten za analize i odluke)
    if not cfg.SPLIT_NOT_IN_TEST:
        return None, None
    rel, split_name = cfg.SPLIT_NOT_IN_TEST
    ref = pd.read_csv(PROJECT_ROOT / rel, dtype={"patch_id": str})
    ids = set(ref.patch_id[ref.split == split_name])
    assert ids, f"{rel} nema nijedan patch u skupu {split_name}"
    mask = V.patch_id.isin(ids).to_numpy()
    info = {"file": rel, "sha256": sha256_file(PROJECT_ROOT / rel), "split": split_name, "patches_in_reference": len(ids),
            "patches_found_here": int(mask.sum())}
    return mask, info


def run(ctx):
    cfg = ctx.cfg
    V = ctx.pa[ctx.pa.valid].reset_index(drop=True).copy()
    not_test, not_test_info = not_in_test_mask(cfg, V)
    search = SplitSearch(ctx, V, not_test)

    if cfg.SPLIT_UNITS == "h3_groups":
        specs = [(cfg.H3_RES, search.group_units(cfg.SPLIT_GROUPS_K, cfg.SEED + 20), cfg.SEED + 10 + cfg.SPLIT_GROUPS_K)]
    else:
        specs = [(res, search.units_for(res), cfg.SEED + 10 + res) for res in cfg.SPLIT_H3_RES_CANDIDATES]
    cand = {}
    for res, units, seed in specs:
        t0 = time.time()
        b_, nv = search.search(units, cfg.SPLIT_SEARCH_K, seed, res)
        if b_ is not None:
            cand[res] = b_
        print(f"H3 rezolucija {res}: jedinica {len(units[1])}, valjanih dodjela {nv}/{cfg.SPLIT_SEARCH_K} ({time.time() - t0:.0f} s)")
    assert cand, "nije nađena nijedna valjana podjela (premalo jedinica za tri skupa?)"

    ctx.split_candidates = pd.DataFrame([dict(
        H3_res=r_, jedinica=b_["n_units"], ocjena=round(b_["score"], 4), max_odstupanje_obiljezja=round(b_["comp"]["max_odstupanje"], 4),
        prsten_pct=round(100 * b_["comp"]["buffer"], 1), train_pct=round(100 * b_["comp"]["train"], 1),
        val_pct=round(100 * b_["comp"]["val"], 1), test_pct=round(100 * b_["comp"]["test"], 1)) for r_, b_ in cand.items()])
    ctx.split_res = min(cand, key=lambda r_: cand[r_]["score"])
    best = cand[ctx.split_res]
    ctx.split_score, ST, BUF = best["score"], best["st"], best["buf"]
    ctx.split_unit_desc = (f"grupe susjednih H3 res {cfg.H3_RES} ćelija (k = {cfg.SPLIT_GROUPS_K}, dobijeno {best['n_units']})"
                           if cfg.SPLIT_UNITS == "h3_groups" else f"H3 rezolucija {ctx.split_res}")
    if min(best["comp"]["val"], best["comp"]["test"]) < cfg.MIN_SPLIT_FRAC or best["comp"]["train"] < cfg.MIN_TRAIN_FRAC:
        print(f"UPOZORENJE: ni jedna dodjela ne ispunjava ciljne udjele (val {best['comp']['val']:.1%}, test {best['comp']['test']:.1%}, "
              f"train {best['comp']['train']:.1%} svih patcheva). Ovo je ograničenje scene i treba ga navesti u radu.")

    V["split_unit"] = [best["uniq"][k] for k in best["codes"]]
    V["split_before_buffer"] = [SPLIT_NAMES[s] for s in ST]
    V["split"] = np.where(BUF, "buffer", V["split_before_buffer"])
    nb_split, nb_dist = _buffer_neighbours(ctx, V, ST, BUF)
    V["buffer_neighbor_split"] = ""
    V["buffer_dist_tiles"] = np.nan
    if BUF.any():
        V.loc[BUF, "buffer_neighbor_split"] = nb_split
        V.loc[BUF, "buffer_dist_tiles"] = nb_dist
    ctx.V = V
    ctx.tables["split"] = _split_table(ctx, V, search)
    plots.split_map(ctx)

    # dokaz bez curenja
    ctx.leak = leak = leakage_checks(V, cfg.PATCH, cfg.BUFFER_TILES)
    assert leak["pixel_overlap_pairs_any"] == 0, "dva patcha dijele piksele"
    assert leak["pixel_overlap_pairs_cross_split"] == 0, "CURENJE: patchevi različitih skupova dijele piksele"
    assert leak["hexes_in_multiple_splits"] == 0, "H3 ćelija je u više skupova"
    assert leak["min_gap_px_cross_split"] is None or leak["min_gap_px_cross_split"] >= leak["required_gap_px"], "razmak između skupova manji od prstena"
    assert leak["ok"]
    for s in SPLIT_NAMES:
        assert (V.split == s).sum() > 0, f"skup {s} je prazan"
    assert (V[V.split.isin(SPLIT_NAMES)].groupby("split_unit").split.nunique() <= 1).all(), "jedinica podjele je u više skupova"
    assert [make_patch_id(h_, r_, c_) for h_, r_, c_ in zip(V.hex_id, V.row, V.col)] == list(V.patch_id), "ID nije stabilan"
    if not_test is not None:
        assert not (not_test & (V.split == "test").to_numpy()).any(), "patch koji ne smije u test je završio u testu"
        not_test_info["final_split_of_these_patches"] = V.split[not_test].value_counts().to_dict()

    # zamrzavanje: splits.csv i hash maski svakog skupa
    splits = V[["patch_id", "hex_id", "split_unit", "split", "split_before_buffer", "buffer_neighbor_split", "buffer_dist_tiles"]].copy()
    splits["split_unit_h3_res"] = ctx.split_res
    splits.to_csv(ctx.out / "splits.csv", index=False)
    ctx.manifest.register(ctx.out / "splits.csv", "ZAMRZNUTA podjela")
    ctx.mask_hash_at_split = {s: split_mask_hash(V, s, ctx.dirs["masks"]) for s in SPLIT_NAMES}
    ctx.manifest.data["derived"]["split"] = {
        "unit_h3_res": ctx.split_res, "candidates": ctx.split_candidates.to_dict(orient="records"), "search_score": ctx.split_score, "search_k": cfg.SPLIT_SEARCH_K,
        "mask_hash_at_split": ctx.mask_hash_at_split, "splits_csv_sha256": sha256_file(ctx.out / "splits.csv"), "leakage_checks": leak}
    if cfg.SPLIT_UNITS != "h3" or not_test is not None:   # samo v3; v2 manifest ostaje isti
        keep = ~BUF
        ctx.manifest.data["derived"]["split"].update(
            unit_kind=ctx.split_unit_desc, components=best["comp"], local_search_moves=best.get("local_search_moves"),
            effective_units=dict(zip(SPLIT_NAMES, search.effective_units(ST, best["codes"], keep))),
            water_edge_patches={s: int(search.water_edge[keep & (ST == k)].sum()) for k, s in enumerate(SPLIT_NAMES)} if search.water_edge is not None else None,
            not_in_test=not_test_info)
    ctx.manifest.save()
