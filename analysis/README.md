# analysis

Analize koje su služile za odluke o skupu. Svaka skripta samo čita zamrznute skupove i rezultate treninga, i ne
mijenja ih. Brojevi iz `docs/dnevnik.md` dolaze iz ovih skripti.

* Mali rezultati: `analysis/results/<ime>.json`, u gitu. Svaki fajl ima rezultate, putanju i hash skripte, seed,
  verzije biblioteka i hash svakog ulaza.
* Veliki međurezultati (logiti, slike): `outputs/analysis/`, van gita.

Pokretanje iz korijena projekta, sa `.venv`:

| Skripta | Šta mjeri | Traje |
|---|---|---|
| `python -m analysis.v2_val_logits` | logiti v2 modela na val skupu, na CPU-u; ulaz za iduće dvije | ~2 min po seed-u |
| `python -m analysis.v2_val_errors` | greške v2 na val-u: spojene klase, zamjene klasa, korekcija `pos_weight`, površine, BF1 | ~5 min |
| `python -m analysis.v2_val_sheets` | pregledne slike ortofoto / OSM / predikcija | ~1 min |
| `python -m analysis.v2_split_simulation` | simulacija podjele sa grupama H3 ćelija, bez modela | ~3 min |
| `python -m analysis.v2_train_labels` | udio piksela koje soft maske mijenjaju, udio homogenih u uzorkovanju | ~1 min |
| `python -m analysis.v3_val_results` | v3 treninzi na val-u: zaglađeno naspram tvrdog (bootstrap po jedinicama), obim zaglađivanja, jedinice, kontekst za v2 | ~4 min |
| `python -m analysis.compare_dirs A B` | poređenje dva izlaza pipeline-a fajl po fajl | zavisi |

Test skup se ni u jednoj analizi ne čita.
