"""Simulacija drugačije podjele na oznakama v2 (bez modela): koliko nezavisnih jedinica dobiju val i test.

Poredi sadašnju podjelu (H3 res 8) sa novom pretragom na res 8 i sa grupama susjednih H3 res 9 ćelija (k = 24, 32,
40). Ocjena podjele je ista za sve varijante: najveće odstupanje udjela klasa, udjela patcheva sa zgradama i udjela
patcheva sa ivicom vode, računato samo na informativnim (nehomogenim) patchevima, plus kazne za premale skupove i
premalo jedinica. Ništa ne upisuje u skup; rezultat je `analysis/results/v2_split_simulation.json`.

    python -m analysis.v2_split_simulation
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common import V2, r, save_result

HOMOGENEOUS, MIN_PATCHES_PER_UNIT = 0.95, 15


def main():
    P = pd.read_csv(V2 / "patches.csv", dtype={"patch_id": str}).reset_index(drop=True)
    px = P[[f"px_{c}" for c in range(5)]].to_numpy(float)
    share = px / np.maximum(px.sum(1, keepdims=True), 1)
    ti, tj = P.tile_i.to_numpy(), P.tile_j.to_numpy()
    NR, NC = ti.max() + 1, tj.max() + 1
    info = ~(share.max(1) >= HOMOGENEOUS)                       # informativan = nije homogen
    edge = (share[:, 4] > 0.05) & (share[:, 4] < 0.95)          # patch sa ivicom vode
    hasb = share[:, 1] >= 0.02
    n_all, n_info = len(P), int(info.sum())

    def feats(sel):
        s = sel & info
        c = px[s].sum(0)
        return np.concatenate([c / max(c.sum(), 1), [hasb[s].mean() if s.any() else 0, edge[s].mean() if s.any() else 0]])

    overall = feats(np.ones(n_all, bool))

    def ring(st):
        G = np.full((NR, NC), -1, int)
        G[ti, tj] = st
        pad = np.pad(G, 1, constant_values=-1)
        flag = np.zeros_like(G, bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    S = pad[1 + dy:1 + dy + NR, 1 + dx:1 + dx + NC]
                    flag |= (S != -1) & (G != -1) & (S != G)
        return flag[ti, tj]

    def evaluate(st, codes, min_units=3):
        keep = ~ring(st)
        dev, sizes, eff = 0.0, [], []
        for s in range(3):
            sel = keep & (st == s)
            if not (sel & info).any():
                return np.inf, None
            dev = max(dev, float(np.abs(feats(sel) - overall).max()))
            sizes.append((sel & info).sum() / n_info)
            _, c = np.unique(codes[sel & info], return_counts=True)
            eff.append(int((c >= MIN_PATCHES_PER_UNIT).sum()))
        pen = (10 * max(0.0, 0.12 - min(sizes[1], sizes[2])) + 10 * max(0.0, 0.5 - sizes[0])
               + 0.5 * max(0, min_units - eff[1]) + 0.5 * max(0, min_units - eff[2]))
        return dev + pen + 0.25 * (~keep).mean(), eff

    def search(codes, K, seed, min_units=3):
        n = codes.max() + 1
        size = np.bincount(codes, minlength=n)
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(K):
            perm = rng.permutation(n)
            cum = np.cumsum(size[perm]) / n_all
            su = np.empty(n, int)
            su[perm] = np.where(cum <= 0.70, 0, np.where(cum <= 0.85, 1, 2))
            sc, eff = evaluate(su[codes], codes, min_units)
            if eff is not None and (best is None or sc < best[0]):
                best = (sc, su.copy())
        sc, su = best
        improved = True
        while improved:                                         # lokalno poboljšanje: jedna jedinica mijenja skup
            improved = False
            for u in rng.permutation(n):
                for s in range(3):
                    if s == su[u]:
                        continue
                    t = su.copy()
                    t[u] = s
                    c2, eff2 = evaluate(t[codes], codes, min_units)
                    if eff2 is not None and c2 < sc - 1e-9:
                        sc, su, improved = c2, t, True
        return su

    def describe(name, st, codes):
        keep = ~ring(st)
        row = dict(variant=name, units=int(codes.max() + 1), buffer_pct=r(100 * (~keep).mean(), 1))
        for s, nm in enumerate(("train", "val", "test")):
            sel = keep & (st == s)
            _, c = np.unique(codes[sel & info], return_counts=True)
            row[nm] = int(sel.sum())
            row[nm + "_informative"] = int((sel & info).sum())
            if nm != "train":
                row[nm + "_units_ge15"] = int((c >= MIN_PATCHES_PER_UNIT).sum())
                row[nm + "_water_edge"] = int((sel & edge).sum())
                row[nm + "_water_pct"] = r(100 * px[sel, 4].sum() / px[sel].sum(), 1)
                row[nm + "_building_pct"] = r(100 * px[sel, 1].sum() / px[sel].sum(), 1)
        row["max_deviation"] = r(max(np.abs(feats(keep & (st == s)) - overall).max() for s in range(3)), 3)
        return row

    rows = []
    code8 = pd.factorize(P.split_unit)[0]
    cur = P.split_before_buffer.map({"train": 0, "val": 1, "test": 2}).to_numpy()
    rows.append(describe("sadašnji (res 8)", cur, code8))
    rows.append(describe("res 8, nova pretraga", search(code8, 20000, 1)[code8], code8))

    cells = P.hex_id.unique()
    xy = np.array([[P.tile_i[P.hex_id == c].mean(), P.tile_j[P.hex_id == c].mean()] for c in cells])
    for k in (24, 32, 40):                                      # kompaktne grupe susjednih ćelija: k-means na centrima ćelija
        rng = np.random.default_rng(k)
        cent = xy[rng.choice(len(xy), k, replace=False)].copy()
        for _ in range(50):
            lab = ((xy[:, None] - cent[None]) ** 2).sum(2).argmin(1)
            for j in range(k):
                if (lab == j).any():
                    cent[j] = xy[lab == j].mean(0)
        code = pd.factorize(P.hex_id.map(dict(zip(cells, lab))).to_numpy())[0]
        rows.append(describe(f"grupe H3 res 9, k={k}", search(code, 6000, k, min_units=4)[code], code))

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    res = dict(patches=n_all, informative=n_info, with_water_edge=int(edge.sum()), homogeneous=int((~info).sum()), variants=rows)
    save_result("v2_split_simulation", res, __file__, [V2 / "patches.csv"], seed="1 za res 8; k za grupe")


if __name__ == "__main__":
    main()
