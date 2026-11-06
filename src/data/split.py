"""Korak split: prostorna podjela po H3 jedinicama, zaštitni prsten, dokaz bez curenja i zamrzavanje.

Podjela se radi odmah poslije generisanja prozora, prije QC-a i zaglađivanja. Nikakav model ne učestvuje u odluci.
"""
from __future__ import annotations

import hashlib
import time

import h3
import numpy as np
import pandas as pd

from src.data import plots
from src.data.patches import make_patch_id
from src.provenance import sha256_file

SPLIT_NAMES = ["train", "val", "test"]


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

    def __init__(self, ctx, V):
        cfg = ctx.cfg
        self.cfg, self.V = cfg, V
        self.n_rows, self.n_cols = ctx.n_rows, ctx.n_cols
        self.cls_px = V[[f"px_{c}" for c in range(cfg.N_CLASSES)]].values.astype(float)
        self.has_b = (V["px_1"] >= cfg.MIN_BUILDING_PX_FOR_QC).to_numpy(float)
        self.homog = (V["homogeneity"] >= cfg.HOMOGENEOUS_FRAC).to_numpy(float)
        self.ti, self.tj = V.tile_i.to_numpy(), V.tile_j.to_numpy()
        self.n_total = len(V)
        self.feat_names = [cfg.CLASS_NAMES[c] for c in range(cfg.N_CLASSES)] + ["patcheva sa zgradama", "homogenih patcheva"]
        self.overall = self.feat_vec(np.ones(self.n_total, bool))

    def feat_vec(self, sel):
        # obilježja za stratifikaciju: udjeli klasa (bez ignore), udio patcheva sa zgradama i udio homogenih patcheva
        c = self.cls_px[sel].sum(0)
        return np.concatenate([c / c.sum(), [self.has_b[sel].mean(), self.homog[sel].mean()]])

    def buffer(self, st):
        return buffer_flags(st, self.ti, self.tj, self.n_rows, self.n_cols, self.cfg.BUFFER_TILES)

    def score(self, st):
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
        comp = dict(max_odstupanje=dev, kazna=pen, buffer=float(buf.mean()), train=fr[0], val=fr[1], test=fr[2])
        return dev + pen + cfg.BUFFER_WEIGHT * float(buf.mean()), comp, buf

    def units_for(self, res):
        # jedinica podjele: H3 ćelija rezolucije res (res = H3_RES: ćelija patcha; manja rezolucija: roditeljska ćelija)
        ids = self.V.hex_id.to_numpy(dtype=object)
        u = ids if res == self.cfg.H3_RES else np.array([h3.cell_to_parent(h_, res) for h_ in ids], dtype=object)
        codes, uniq = pd.factorize(u)
        return codes, [str(x) for x in uniq]

    def search(self, res, K, seed):
        cfg = self.cfg
        r_tr, r_va = cfg.SPLIT_RATIOS["train"], cfg.SPLIT_RATIOS["val"]
        codes, uniq = self.units_for(res)
        n_units = len(uniq)
        unit_tiles = np.bincount(codes)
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
            st = s_unit[codes]
            sc, comp, buf = self.score(st)
            if comp is None:
                continue
            n_valid += 1
            if best is None or sc < best["score"]:
                best = dict(score=sc, st=st.copy(), buf=buf.copy(), comp=comp, res=res, n_units=n_units, codes=codes, uniq=uniq)
        return best, n_valid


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


def run(ctx):
    cfg = ctx.cfg
    V = ctx.pa[ctx.pa.valid].reset_index(drop=True).copy()
    search = SplitSearch(ctx, V)

    cand = {}
    for res in cfg.SPLIT_H3_RES_CANDIDATES:
        t0 = time.time()
        b_, nv = search.search(res, cfg.SPLIT_SEARCH_K, cfg.SEED + 10 + res)
        if b_ is not None:
            cand[res] = b_
        print(f"H3 rezolucija {res}: jedinica {len(search.units_for(res)[1])}, valjanih dodjela {nv}/{cfg.SPLIT_SEARCH_K} ({time.time() - t0:.0f} s)")
    assert cand, "nije nađena nijedna valjana podjela (premalo jedinica za tri skupa?)"

    ctx.split_candidates = pd.DataFrame([dict(
        H3_res=r_, jedinica=b_["n_units"], ocjena=round(b_["score"], 4), max_odstupanje_obiljezja=round(b_["comp"]["max_odstupanje"], 4),
        prsten_pct=round(100 * b_["comp"]["buffer"], 1), train_pct=round(100 * b_["comp"]["train"], 1),
        val_pct=round(100 * b_["comp"]["val"], 1), test_pct=round(100 * b_["comp"]["test"], 1)) for r_, b_ in cand.items()])
    ctx.split_res = min(cand, key=lambda r_: cand[r_]["score"])
    best = cand[ctx.split_res]
    ctx.split_score, ST, BUF = best["score"], best["st"], best["buf"]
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

    # zamrzavanje: splits.csv i hash maski svakog skupa
    splits = V[["patch_id", "hex_id", "split_unit", "split", "split_before_buffer", "buffer_neighbor_split", "buffer_dist_tiles"]].copy()
    splits["split_unit_h3_res"] = ctx.split_res
    splits.to_csv(ctx.out / "splits.csv", index=False)
    ctx.manifest.register(ctx.out / "splits.csv", "ZAMRZNUTA podjela")
    ctx.mask_hash_at_split = {s: split_mask_hash(V, s, ctx.dirs["masks"]) for s in SPLIT_NAMES}
    ctx.manifest.data["derived"]["split"] = {
        "unit_h3_res": ctx.split_res, "candidates": ctx.split_candidates.to_dict(orient="records"), "search_score": ctx.split_score, "search_k": cfg.SPLIT_SEARCH_K,
        "mask_hash_at_split": ctx.mask_hash_at_split, "splits_csv_sha256": sha256_file(ctx.out / "splits.csv"), "leakage_checks": leak}
    ctx.manifest.save()
