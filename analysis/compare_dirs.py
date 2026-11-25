"""Poređenje dva izlazna direktorijuma pipeline-a, fajl po fajl (samo čitanje).

Ovim je dokazano da kod u `src/` daje iste izlaze kao stari notebook i da izmjene za v3 ne mijenjaju v2.
Preskaču se `osm_cache/` i `figures/`, fajlovi sa vremenom nastanka (`manifest.json`, `dataset_card.md`,
`outputs_hashes.csv`) i `.gpkg` fajlovi, koji u sebi nose vrijeme upisa.

    python -m analysis.compare_dirs <direktorijum A> <direktorijum B>
"""
from __future__ import annotations

import sys
from pathlib import Path

from src.provenance import sha256_file

SKIP_TOP = {"osm_cache", "figures"}
TIMESTAMPED = {"manifest.json", "dataset_card.md", "outputs_hashes.csv"}


def files(root):
    return {str(p.relative_to(root)).replace("\\", "/"): p for p in root.rglob("*")
            if p.is_file() and p.relative_to(root).parts[0] not in SKIP_TOP}


def compare(a, b):
    fa, fb = files(Path(a)), files(Path(b))
    same, diff, skipped = 0, [], []
    for k in sorted(set(fa) & set(fb)):
        if Path(k).name in TIMESTAMPED or k.endswith(".gpkg"):
            skipped.append(k)
        elif sha256_file(fa[k]) == sha256_file(fb[k]):
            same += 1
        else:
            diff.append(k)
    return dict(same=same, different=diff, only_a=sorted(set(fa) - set(fb)), only_b=sorted(set(fb) - set(fa)), skipped=skipped)


def main():
    res = compare(sys.argv[1], sys.argv[2])
    print(f"isti fajlovi: {res['same']} | različiti: {len(res['different'])} | samo u A: {len(res['only_a'])} | "
          f"samo u B: {len(res['only_b'])} | preskočeni: {res['skipped']}")
    for name in ("different", "only_a", "only_b"):
        if res[name]:
            print(name, res[name][:25])
    sys.exit(1 if res["different"] else 0)


if __name__ == "__main__":
    main()
