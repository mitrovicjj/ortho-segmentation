# Dnevnik odluka i eksperimenata

Ovdje se bilježi svaka odluka o skupu i treningu i svaka analiza na kojoj se odluka zasniva, hronološki. Svaki
unos ima datum, šta je urađeno ili odlučeno, zašto, brojeve i gdje je dokaz. Brojevi se ne prepisuju iz sjećanja:
dolaze iz fajla koji je naveden kao dokaz, a analize se mogu ponoviti skriptama iz `analysis/` (vidi
`analysis/README.md`). Dnevnik se dopunjuje u istom commitu kao i posao na koji se odnosi.

Oznake: **v2** = `outputs/dataset_v2` (5 klasa), **v3** = `outputs/dataset_v3` (4 klase). Test skup se ne koristi
ni za jednu odluku. Evaluiran je tačno jednom, 2026-11-30, za radni model (v3, tvrde maske), poslije zamrzavanja
konfiguracije.

---

## 2026-11-03 · Zamrznut `dataset_v2`

* **Šta:** skup sa 5 klasa (0 background, 1 building, 2 vegetation, 3 road, 4 water) iz OSM-a, patchevi 640×640,
  10 cm/px, CRS EPSG:32634. Napravljen notebookom `legacy/notebooks/dataset_preparation.ipynb`.
* **Brojevi:** 1932 patcha: train 1002, val 221, test 270, prsten 439. Podjela po H3 res 8 (18 jedinica; val i test
  imaju po 2 jedinice). 74 train patcha imaju soft masku (σ = 2 px). Ignore je 5.34% piksela, od toga 1.31% iz
  ExG pravila (vizuelno zeleni background piksel → ignore).
* **Dokaz:** `outputs/dataset_v2/manifest.json`, `dataset_card.md`; hash svih fajlova je u
  `tests/golden/dataset_v2.json`, a provjerava ga `tests/golden/test_golden_baseline.py`.

## 2026-11-05 · Prvi puni trening na v2 (Colab, T4)

* **Šta:** SegFormer-B1 (ADE20K), BCE sa `pos_weight` + Dice, 2 seed-a, early stopping na val mIoU.
* **Brojevi:** val mIoU 0.6044 (seed 42, najbolja epoha 10) i 0.5915 (seed 123, epoha 13). Bez patcheva sa QC
  oznakom: 0.414 i 0.396.
* **Dokaz:** `outputs/training_v2/final/seed*/` (preuzeto sa Drive-a), tačne vrijednosti i hash `best.pt` u
  `tests/golden/val_metrics.json`, provjera u `tests/golden/test_golden_training.py`.

## 2026-11-05 · Priprema skupa prebačena u `src/` (bez promjene ponašanja)

* **Šta:** logika notebooka je u `src/data/`, komanda `python -m src.pipeline <korak>`. Stari notebook je u `legacy/`.
* **Dokaz da je ponašanje isto:** cijela scena, novi kod naspram `outputs/dataset_v2`: 4066 fajlova isto,
  0 različito. 100 fajlova `.tif.aux.xml` postoji samo u starom skupu; to su statistike koje je dodao QGIS, a ne
  izlaz pipeline-a. Preskočeno je 5 fajlova sa vremenom nastanka (`manifest.json`, `dataset_card.md`,
  `outputs_hashes.csv` i dva `.gpkg`) i slike u `figures/`. Probni skup od 120 patcheva: 380 fajlova isto, 0 različito.
* **Dokaz:** commit `6b752ee`; alat za poređenje je `analysis/compare_dirs.py`.

## 2026-11-05 · Analiza grešaka v2 na val skupu

Sve na val skupu, bez treninga. Skripte: `analysis/v2_val_logits.py`, `analysis/v2_val_errors.py`,
`analysis/v2_val_sheets.py`; rezultati u `analysis/results/v2_val_errors.json` i `v2_val_sheets.json`.

| Mjera | seed 42 | seed 123 |
|---|---|---|
| CPU ponavlja sačuvani T4 rezultat: mIoU | 0.604445 naspram 0.604440 | 0.591454 naspram 0.591453 |
| mIoU | 0.6044 | 0.5915 |
| mIoU bez QC patcheva | 0.4141 | 0.3964 |
| mIoU bez klase water | 0.5069 | 0.4908 |
| mIoU kad su background i vegetation jedna klasa | **0.7075** | **0.7084** |
| IoU spojene klase background+vegetation | 0.7778 | 0.7733 |
| udio grešaka koje su zamjena background ↔ vegetation | 45.8% | 49.3% |
| udio grešaka u kojima učestvuje background | 91.0% | 92.9% |
| predviđena / OSM površina puteva | 1.387 | 1.442 |

* **Po jedinici podjele (seed 42 / 123):** jedinica `881e1b12bdfffff` (39 patcheva) je samo voda; `881e1b12a7fffff`
  (119 patcheva) 0.467 / 0.431; `881e1b10c3fffff` (63 patcha) 0.469 / 0.416. Val skup tako ima samo 2 jedinice sa
  više klasa, pa je ocjena nestabilna.
* **Korekcija logita za ln(`pos_weight`)** (samo mjerenje, model nije mijenjan): mIoU 0.6044 → 0.6147 i
  0.5915 → 0.5984; IoU background 0.335 → 0.379 i 0.323 → 0.359. Mali, ali dosljedan dobitak; u treningu nije
  primijenjen.
* **BF1 zgrada (seed 42)** na tolerancijama 1, 2, 3, 5, 9, 15, 20, 30, 45 px: 0.032, 0.054, 0.079, 0.125, 0.207,
  0.323, 0.407, 0.542, 0.690. Referenca: ista OSM maska pomaknuta za 16 px daje 0.889 već na 20 px. Nizak BF1 zato
  nije samo posljedica jednog zajedničkog pomaka oznaka.
* **Zaključak:** najveći izvor grešaka je granica background/vegetation. Na slikama (`outputs/analysis/v2_sheet_bg_veg.png`)
  OSM background u tim patchevima sadrži nemapirane livade, njive i drveće.

## 2026-11-05 · Odluka: `dataset_v3` spaja background i vegetation

* **Odluka:** u v3 su background i vegetation jedna klasa. Ostale klase ostaju: building, road, water.
* **Zašto:** zamjena background ↔ vegetation čini 46–49% svih grešaka, a OSM ne razlikuje pouzdano te dvije
  klase. Sa spojenim klasama v2 modeli imaju mIoU 0.708 na val-u; to je referenca za poređenje sa v3.
* **Odbijeno:** preuzimanje dodatnih OSM tagova ili drugih izvora za vegetaciju. Cilj je jednostavna verzija ideje.
* **Posljedica:** ExG pravilo (zeleni background → ignore) gubi svrhu i u v3 je isključeno, pa se tih 1.31% piksela
  vraća u spojenu klasu.
* **Ograničenje poređenja:** v2 modeli se ne mogu ocijeniti na novom v3 val skupu, jer su neki v3 val patchevi bili
  u v2 treningu. Poređenje v2 (0.708, v2 val) i v3 (v3 val) zato ne razdvaja efekat spajanja od efekta nove podjele.

## 2026-11-05 · Simulacija nove podjele

* **Šta:** samo na oznakama v2, bez modela. Skripta `analysis/v2_split_simulation.py`, rezultat
  `analysis/results/v2_split_simulation.json`. "Stvarna jedinica" = jedinica sa bar 15 informativnih patcheva u skupu.

| Varijanta | prsten | val (informativnih) | test (informativnih) | stvarnih jedinica val + test | patcheva sa ivicom vode val / test | najveće odstupanje obilježja |
|---|---|---|---|---|---|---|
| sadašnja (H3 res 8) | 22.7% | 221 (137) | 270 (203) | 2 + 2 | 3 / 29 | 0.128 |
| res 8, nova pretraga | 19.8% | 303 (191) | 243 (169) | 3 + 3 | 22 / 8 | 0.075 |
| grupe H3 res 9, k = 24 | 23.7% | 186 (160) | 186 (172) | 4 + 4 | 11 / 0 | 0.112 |
| **grupe H3 res 9, k = 32** | 22.0% | 208 (161) | 244 (188) | **4 + 4** | **11 / 8** | **0.052** |
| grupe H3 res 9, k = 40 | 23.9% | 195 (156) | 171 (150) | 5 + 4 | 0 / 11 | 0.111 |

* **Odluka:** v3 koristi grupe susjednih H3 res 9 ćelija (k = 32), uz udio patcheva sa ivicom vode kao obilježje.
  Jedini kandidat sa bar 4 stvarne jedinice i ivicama vode u oba skupa.
* **Dodatno pravilo:** nijedan v2 val patch ne smije u v3 test, jer je v2 val korišten za ove analize i odluke.
  v2 test nikad nije evaluiran, pa smije u bilo koji v3 skup.

## 2026-11-05 · Homogeni patchevi ostaju

* **Šta:** homogeni patch (≥ 95% jedne klase) se ne briše; u train-u dobija težinu uzorka 0.3, a u val/test samo oznaku.
* **Zašto:** u v2 je 248 homogenih train patcheva, a oni čine samo 9.7% uzorkovanja u treningu, pa njihovo
  brisanje modelu skoro ništa ne donosi. Pravilo projekta je da se patchevi ne brišu bez razloga.
* **Plan za evaluaciju v3:** glavna metrika se izvještava i bez homogenih patcheva, a otvorena voda posebno
  (još nije urađeno u notebooku).
* **Dokaz:** `analysis/results/v2_train_labels.json`.

## 2026-11-06 · Soft maske u v2: obim

* **Brojevi:** 74 od 1002 train patcha imaju soft masku. Oni nose 7.47% validnih train piksela, a cilj se
  stvarno mijenja (najveća vjerovatnoća ispod 0.99) na 11.68% piksela u tim patchevima, odnosno na **0.87% svih
  train piksela**. Najvjerovatnija klasa se promijeni na 16 927 piksela.
* **Zapis odluka:** nijedan red u v2 `cleaning_decisions.csv` ne bilježi zaglađivanje. 33 od 74 patcha imaju red iz
  drugog razloga (težina zbog homogenosti ili slabog dokaza o ivicama). To je ograničenje v2 koje se navodi u radu;
  v2 se ne mijenja.
* **Dokaz:** `analysis/results/v2_train_labels.json`.

## 2026-11-06 i 2026-11-25 · Odluka o zaglađivanju (label smoothing)

* **2026-11-06:** glavni rad ne koristi soft maske ako ne donose poboljšanje, a rad navodi izmjereni uticaj.
* **2026-11-25:** poređenje sa samo 74 zaglađena patcha ne bi ništa pokazalo: mijenja se 0.87% piksela, a dva
  seed-a se već razlikuju za 0.013 mIoU. Zato se mjeri zaglađivanje **svih** train maski.
* **Plan:** v3 nema soft maski. Rade se dva v3 treninga sa istim podešavanjima i istim seed-ovima: glavni sa tvrdim
  maskama i jedan sa svim train maskama zaglađenim (σ = 2 px). Val i test su uvijek tvrdi. Poređenje samo na val-u.
* **Napomena:** profesorov opis traži zaglađivanje samo u zonama guste izgradnje sa nesigurnim preklapanjem. Trening
  sa svim zaglađenim maskama je zato širi test: provjera da li zaglađivanje uopšte pomaže.
* **Otvoreno:** pravilo "Ne primjenjuj label smoothing" u `CLAUDE.md` treba izuzetak za taj jedan trening; još nije upisan.

## 2026-11-19 · Ponovljena evaluacija v2 u Colab-u i ONNX eksport

* **Šta:** isti notebook (`notebooks/train_eval_dataset_v2.ipynb`, kod bez izmjena) sa novim verzijama u Colab-u
  (torch 2.14.1, transformers 5.22.1). Trening je preskočen (`RETRAIN=False`), korišteni su isti `best.pt`. Datum je
  iz model card-a u izlazu; notebook sa izlazima je sačuvan 2026-11-25 kao `train_eval_dataset_v2_ran_25-11-2026.ipynb`.
* **Brojevi:** val mIoU 0.604 i 0.591, isto kao 2026-11-05. ONNX `model_b1.onnx`: najveća razlika logita 4.8e-6,
  predviđene klase 100% iste; `model_dynamic.onnx` radi za batch 1 i 4. Test nije evaluiran (`RUN_TEST=False`).
* **Dokaz:** izlazi notebooka; ONNX i model card su na Drive-u (`ortho-training-v2/final/`), lokalno još nisu preuzeti.

## 2026-11-25 · Odluka: trening ostaje u notebooku dok ne postoji validan model

* **Odluka:** trening i evaluacija se ne prebacuju u `src/` prije nego što postoji validan model. v3 se trenira kroz
  kopiju notebooka (4 klase, putanje, prekidač za zaglađivanje).

## 2026-11-25 · Analize prebačene u repo

* **Šta:** skripte analiza su bile samo u privremenom folderu. Sada su u `analysis/`, a rezultati u
  `analysis/results/`. Ponovo su izvršene i daju iste brojeve kao 2026-11-05 i 2026-11-06 (vrijednosti u ovom
  dnevniku su iz tih ponovljenih izvršavanja).

## 2026-11-25 · Napravljen i zamrznut `dataset_v3`

* **Komanda:** `python -m src.pipeline report --version v3` (7 min). Konfiguracija je `config_v3()` u
  `src/config.py`; manifest ima `code_hash` `8723801985820e08…`, isti kao kod u commitu ovog unosa.
* **Šta je isto kao u v2:** ortofoto, OSM snapshot, očišćeni slojevi, poravnanje i mreža patcheva (1932 patcha,
  isti `patch_id`). Slike su bajt po bajt iste kao u v2.
* **Šta je drugačije:** 4 klase (0 background, koji uključuje OSM vegetaciju; 1 building; 2 road; 3 water), bez ExG
  pravila, bez soft maski i nova podjela.
* **Provjera piksel po piksel** (`tests/golden/test_dataset_v3.py`, svih 1932 patcha): gdje v2 nije ignore, v3 je
  tačno preslikana v2 klasa; gdje je v2 ignore, v3 je ignore ili background, i background je tačno onoliko piksela
  koliko je ExG pravilo u v2 isključilo. Ignore je 4.03% piksela (v2: 5.34%). Nijedna soft maska ne postoji.
* **Podjela:**

| | v2 | v3 |
|---|---|---|
| jedinica | H3 res 8 (18) | grupe susjednih H3 res 9 ćelija (32) |
| train / val / test / prsten | 1002 / 221 / 270 / 439 | 990 / 205 / 242 / 495 |
| stvarnih jedinica (≥ 15 patcheva) val / test | 2 / 2 | **6 / 7** |
| patcheva sa ivicom vode val / test | 3 / 29 | 15 / 10 |
| prsten | 22.7% | 25.6% |
| najveće odstupanje obilježja iz pipeline-a (v3 ima i ivicu vode, pa nije sasvim uporedivo) | 0.063 | 0.023 |

* **v2 val patchevi u v3:** 195 u train, 7 u val, 19 u prstenu, 0 u testu. v2 test patchevi (nikad evaluirani): 242 u
  train, 8 u test, 20 u prstenu.
* **Provjera curenja**, ponovljena nezavisno od pipeline-a: između patcheva različitih skupova su najmanje 2 patcha
  prstena (128 m), kao i u v2; nijedan par patcheva iz različitih skupova se ne dodiruje ni dijagonalno; svaka od 88 H3
  ćelija i svaka od 32 jedinice je u samo jednom skupu; maske se nisu promijenile od podjele; paket za Colab ne sadrži
  nijedan patch iz prstena. QC prag je izveden samo iz train-a. Oznake svih patcheva su korištene samo za stratifikaciju
  (udjeli klasa), što je uobičajeno i ne otkriva ništa o modelu. Testovi: `test_v3_patches_of_different_splits_never_touch`,
  `test_v3_every_h3_cell_and_split_unit_is_in_one_split`, `test_no_v2_val_patch_in_v3_test`.
* **Klasni balans (% piksela, train / val / test):** background 53.4 / 54.6 / 56.2, building 17.3 / 13.6 / 14.4,
  road 6.1 / 7.1 / 8.0, water 23.2 / 24.7 / 21.4.
* **QC:** 309 homogenih train patcheva (težina 0.3, 13.0% uzorkovanja), 131 sa slabim dokazom o ivicama (težina
  0.5); u val i test samo oznake. Spajanje klasa povećava broj homogenih patcheva (v2: 248).
* **Cijena nove podjele:** prsten je veći, pa train ima 12 patcheva manje nego u v2, a val 16 manje.
* **Dokaz:** `outputs/dataset_v3/manifest.json`, `dataset_card.md`, `figures/08_podjela.png`; golden vrijednosti u
  `tests/golden/dataset_v3.json`.
* **Paket za Colab:** `python -m src.pack outputs/dataset_v3 outputs/dataset_v3_pack.zip`: 2883 fajla (1437 patcheva
  bez prstena, slika i maska, plus 9 fajlova sa metapodacima), 2.356 GB, sha256 `af5d22a494b20f570565ea4b09fed1c4d949e58b2bd2a6da537b483397a6c481`.

## 2026-11-25 · Notebook za v3 trening

* **Šta:** `notebooks/train_eval_dataset_v3.ipynb`, kopija v2 notebooka sa 57 izmjena. Model, loss, augmentacija,
  hiperparametri, seed-ovi (42, 123), CRF, ONNX i zaštita testa su isti kao u v2.
* **Izmjene:** 4 klase; putanje `dataset_v3` i `dataset_v3_pack.zip`; prekidač `SMOOTH_ALL_TRAIN` (zaglađuje sve
  train maske pri učitavanju, σ = 2 px, ista funkcija kao `src/data/smooth.py`; val i test su uvijek tvrdi);
  rezultati u `ortho-training-v3/` ili `ortho-training-v3-smooth-all/`; bootstrap intervali po jedinicama podjele
  umjesto po H3 ćelijama; dodatne metrike mIoU bez homogenih patcheva i mIoU bez klase water; provjera da verzija i
  klase skupa odgovaraju notebooku.
* **Zašto bootstrap po jedinicama:** jedinice podjele su ono što je nezavisno dodijeljeno skupovima; susjedne H3
  ćelije unutar jedinice su međusobno zavisne, pa bootstrap po ćelijama daje preuske intervale. v2 i v3 intervali
  zato nisu direktno uporedivi.
* **Lokalna provjera (bez pravog treninga):** cijeli notebook je izvršen na CPU-u u `SANITY` režimu (48 train / 24 val
  patcha, 2 epohe), sa malim modelom sa slučajnim težinama umjesto preuzetog SegFormer-B1, u oba načina. Sve ćelije
  prolaze, uključujući nove provjere: val cilj je uvijek tvrda maska, a train cilj je zaglađen tačno kad je prekidač
  uključen. ONNX sa 4 izlazna kanala prolazi provjeru. DenseCRF lokalno nije provjeren (`pydensecrf` nije instaliran),
  a test ćelija nije pokretana.

## 2026-11-25 · Krajevi redova u kodu (`.gitattributes`)

* **Problem:** git na Windows-u (`core.autocrlf = true`) pri checkout-u prebacuje fajlove na Windows kraj reda.
  U svježem klonu repoa `code_hash` je zato bio `ddcedbf803ea…` umjesto `8723801985820e08…`, iako je kod isti, a bash
  skripte iz `zadatak_b/scripts/` su dobile Windows kraj reda, sa kojim na Fedori ne rade.
* **Rješenje:** `.gitattributes` drži `.py` i `.sh` fajlove uvijek sa Unix krajem reda. Provjereno na novom klonu:
  0 Windows krajeva redova i `code_hash` `8723801985820e08…`, isti kao u manifestu v3. Svi `.py` i `.sh` fajlovi u
  commitima su već bili u Unix obliku, pa se sadržaj nijednog fajla nije promijenio.

## 2026-11-25 (trening) i 2026-11-30 (analiza) · Prva dva v3 treninga: tvrde i zaglađene train maske

* **Šta:** `notebooks/train_eval_dataset_v3.ipynb` u Colab-u (T4, torch 2.14.1, transformers 5.22.1), dva puta sa
  istim podešavanjima i seed-ovima 42 i 123: `SMOOTH_ALL_TRAIN = False` (glavni trening) i `True` (sve train maske
  zaglađene, σ = 2 px). Test nije evaluiran (`RUN_TEST = False`). Izlazi su preuzeti sa Drive-a u
  `outputs/ortho-training-v3/final/` i `outputs/ortho-training-v3-smooth-all/final/`.
* **Analiza:** `python -m analysis.v3_val_results` (~4 min), rezultat `analysis/results/v3_val_results.json`. Svi
  brojevi u ovom unosu su iz tog fajla ili iz `val_aggregate_over_seeds.csv`, `crf_tuning_val.csv` i
  `onnx_report.json` u folderima runova.
* **Integritet:** sha256 oba `best.pt` i oba ONNX fajla se poklapa sa `run_manifest.json`. Hash train/val/test maski
  je isti kao u `tests/golden/dataset_v3.json`, a `dataset_hash` je isti kao u lokalnom manifestu v3. mIoU izračunat
  iz sačuvanih per-patch matrica konfuzije je tačno onaj koji je notebook ispisao.
* **Tok treninga:** u sva četiri treninga najbolja epoha je 9, a early stopping staje na epohi 17 (strpljenje 8).
  Epoha traje ~163 s sa tvrdim maskama i ~226 s sa zaglađivanjem, jer se soft maske računaju pri učitavanju.

| Val (srednja vrijednost ± std preko 2 seed-a) | tvrde maske | sve train maske zaglađene |
|---|---|---|
| mIoU | **0.6679 ± 0.0022** | 0.6680 ± 0.0024 |
| mIoU bez homogenih patcheva | 0.6127 ± 0.0091 | 0.6122 ± 0.0084 |
| mIoU bez QC oznaka | 0.6145 ± 0.0085 | 0.6142 ± 0.0079 |
| mIoU bez klase water | 0.5716 ± 0.0009 | 0.5719 ± 0.0013 |
| IoU background / building / road / water | 0.763 / 0.601 / 0.351 / 0.957 | 0.764 / 0.600 / 0.352 / 0.956 |
| BF1 building @ 3 px / 9 px | 0.098 / 0.259 | 0.098 / 0.260 |
| AP50 zgrada (sve veličine) | 0.285 | 0.286 |

* **95% intervali (bootstrap po 7 jedinica podjele), tvrde maske:** mIoU 0.669 [0.621, 0.709] (seed 42) i
  0.666 [0.619, 0.707] (seed 123).

### Zaglađivanje: nema mjerljivog uticaja

* **Razlika zaglađeno − tvrdo, isti seed, isti val patchevi:** mIoU +0.0002 [−0.0001, +0.0007] (seed 42) i
  +0.00002 [−0.0001, +0.0003] (seed 123). Srednji BF1 na 3 px: −0.0022 i −0.0001.
* **Referenca za šum:** dva seed-a sa istim maskama se razlikuju za −0.0032 [−0.0093, +0.0033] mIoU, dakle oko 18
  odnosno 160 puta više od efekta zaglađivanja. Interval iznad pokriva samo izbor val patcheva, ne slučajnost treninga.
* **Predikcije su skoro iste:** između tvrdog i zaglađenog modela promijenjeno je najmanje 0.48% (seed 42) i 0.08%
  (seed 123) val piksela, a između dva seed-a najmanje 3.3%. Kroz svih 17 epoha val mIoU zaglađenog i tvrdog
  treninga sa istim seed-om se razlikuje najviše za 0.0013; između dva seed-a ta razlika ide do 0.031.
* **Zašto je efekat tako mali:** σ = 2 px mijenja cilj (najveća vjerovatnoća ispod 0.99) na 4.63% validnih train
  piksela, ali sa OSM klase pomjera samo **0.80% ukupne mase cilja**. OSM klasa ostaje najvjerovatnija na svim
  pikselima osim 0.02%. 2 px su 20 cm, dok su greške OSM granica mnogo veće (BF1 je nizak i na 9 px, vidi analizu
  v2 od 2026-11-05).
* **Posljedica (po odluci od 2026-11-06):** glavni model ostaje v3 sa tvrdim maskama. Za rad: "Zaglađivanje svih
  train maski (σ = 2 px) nije promijenilo val mIoU izvan šuma treninga (+0.0002 i +0.00002 za dva seed-a)."

### v3 model po klasama i odnos prema v2

| | v2, klase spojene poslije predikcije, v2 val (seed 42 / 123) | v3, tvrde maske, v3 val (seed 42 / 123) |
|---|---|---|
| mIoU | 0.7075 / 0.7084 | 0.6695 / 0.6663 |
| mIoU bez klase water | 0.612 / 0.613 | 0.572 / 0.571 |
| IoU background (+ vegetation) | 0.778 / 0.773 | 0.766 / 0.760 |
| IoU building | 0.690 / 0.686 | 0.603 / 0.598 |
| IoU road | 0.368 / 0.380 | 0.347 / 0.356 |
| IoU water | 0.994 / 0.994 | 0.961 / 0.952 |
| predviđena / OSM površina: building | 1.21 (seed 42) | 1.14 / 1.16 |
| predviđena / OSM površina: road | 1.39 / 1.44 | 1.12 / 1.09 |

* **Poređenje nije čisto:** 184 od 205 v3 val patcheva su bili u v2 train-u (14 u v2 prstenu, 7 u v2 val-u), pa v2
  model nije moguće ocijeniti na v3 val-u. Razlika 0.708 naspram 0.668 zato miješa efekat spajanja klasa sa težim i
  drugačijim val skupom. v2 val ima jednu jedinicu od 39 patcheva koja je samo voda (IoU water 0.994), a v3 val ima 6
  stvarnih jedinica i 15 patcheva sa ivicom vode. Najveća razlika je kod zgrada (0.690 naspram 0.600).
* **Šta se ipak vidi:** v3 model manje precjenjuje puteve (predviđena površina je 1.09–1.12 OSM površine, u v2
  1.39–1.44) i nešto manje zgrade. To je mjerenje na različitim val skupovima, ne dokaz uzroka.
* **Čišće poređenje je moguće na 211 patcheva** koji nisu bili ni u train-u ni u testu nijednog modela (190 iz v3
  prstena i 21 iz v3 val-a; u v2 su to 185 patcheva prstena i 26 val). Treba inference oba modela na CPU-u. Još nije
  urađeno; patchevi iz prstena su susjedni train patchevima, pa bi oba rezultata bila optimistična.
* **Po jedinici podjele (tvrde maske):** mIoU 0.48–0.67, uz jednu malu jedinicu od 8 patcheva koja je samo voda
  (1.0). Najslabija je `grupa19` (50 patcheva, ivica vode, 0.4% zgrada i 5.1% puteva): IoU building 0.07 i road
  0.15. Road je najslabija klasa u svim jedinicama (0.15–0.47).
* **CRF:** na 40 val patcheva za podešavanje nijedna od 8 kombinacija ne povećava mIoU (bez CRF-a 0.693, najbolji
  CRF 0.688; zaglađeni model 0.694 i 0.690). CRF podiže BF1 na 3 px (0.063 → do 0.086), ali se po pravilu
  notebooka ne primjenjuje jer ne povećava mIoU.
* **ONNX (tvrde maske):** izvezen seed 42 (bolji val mIoU). `model_b1.onnx`: najveća razlika logita 4.8e-6, predviđene
  klase 100% iste kao u PyTorch-u; `model_dynamic.onnx` radi za batch 1 i 4. Izlaz `[N, 4, 640, 640]`, klase 0
  background, 1 building, 2 road, 3 water. sha256 `a63d3b959e42c164…`.
* **Porijeklo koda:** `run_manifest.json` ima `git_commit: unknown` (Colab nema repo) i ne bilježi hash notebooka.
  Run se sa `notebooks/train_eval_dataset_v3.ipynb` iz commita `c98c18e` povezuje samo datumom i konfiguracijom u
  manifestu.

## 2026-11-30 · Odluka: radni model je v3 sa tvrdim maskama; konfiguracija zamrznuta

* **Odluka:** radni model je v3 sa tvrdim maskama, oba seed-a se izvještavaju, a za ONNX i dio B koristi se seed 42
  (`outputs/ortho-training-v3/final/model_b1.onnx`, sha256 `a63d3b959e42c164…`). Bez CRF-a i bez zaglađivanja.
* **Zašto:** zaglađivanje nema mjerljiv uticaj, CRF ne povećava val mIoU, a dva seed-a se razlikuju za samo
  0.003 val mIoU. Seed 42 ima bolji val mIoU (0.669 naspram 0.666). Korekcija logita za ln(`pos_weight`) nije
  primijenjena.
* **Posljedica:** poslije ovog unosa model se ne mijenja na osnovu test rezultata.
* **Uz to:** `zadatak_b/compare.py` broji 4 klase (commit `53ed89a`).

## 2026-11-30 · Test radnog modela (jednom)

* **Šta:** isti notebook u Colab-u sa `RUN_TEST = True`, `RUN_CRF_TUNING = False` (CRF je odbijen na val-u, pa se
  na testu ocjenjuje samo varijanta bez CRF-a), `RETRAIN = False`, `SMOOTH_ALL_TRAIN = False`. Evaluirano
  2026-11-30T08:03:20Z, bez ponavljanja (`forced_repeat: false`), `config_hash` `711cd1df689041d1…`.
* **Provjere da je ocijenjen pravi model:** vrijeme treninga i najbolja epoha u `train_done.json` su isti kao
  2026-11-25, pa trening nije ponovljen. sha256 oba `best.pt` i oba ONNX fajla je isti kao prije testa, a val mIoU
  (0.669 i 0.666) je nepromijenjen. U manifestu su `SMOOTH_ALL_TRAIN: false` i `crf: null`.

| Test, 242 patcha, 9 jedinica podjele (mean ± std preko 2 seed-a) | test | val (radi poređenja) |
|---|---|---|
| mIoU | **0.6802 ± 0.0002** | 0.6679 ± 0.0022 |
| mIoU bez homogenih patcheva (167 patcheva) | 0.6273 ± 0.0071 | 0.6127 ± 0.0091 |
| mIoU bez QC oznaka (143 patcha) | 0.6245 ± 0.0083 | 0.6145 ± 0.0085 |
| mIoU bez klase water | 0.5803 ± 0.0009 | 0.5716 ± 0.0009 |
| IoU background / building / road / water | 0.752 / 0.543 / 0.447 / 0.980 | 0.763 / 0.601 / 0.351 / 0.957 |
| BF1 building @ 3 px / 9 px | 0.082 / 0.214 | 0.098 / 0.259 |
| AP50 zgrada: sve / velike | 0.187 / 0.451 | 0.285 / 0.506 |

* **Po seed-u (95% interval, bootstrap po 9 jedinica):** mIoU 0.6803 [0.418, 0.720] (seed 42) i 0.6801
  [0.420, 0.715] (seed 123).
* **Preciznost / odziv (seed 42):** building 0.652 / 0.770, road 0.544 / 0.703, background 0.897 / 0.822,
  water 0.996 / 0.986. Predviđena površina je 1.18 OSM površine za zgrade i 1.29 za puteve (seed 123: 1.19 i
  1.21), dakle model precjenjuje obje klase, kao i na val-u.
* **Tumačenje za rad:**
  * Test (0.680) je blizu val-a (0.668), pa izbor modela na val-u nije dao optimističnu procjenu.
  * Ukupni broj je stabilan, ali se klase razlikuju više: putevi su na testu bolji (0.447 naspram 0.351), a zgrade
    slabije (0.543 naspram 0.601; AP50 0.187 naspram 0.285). Razlog je sadržaj jedinica u svakom skupu, ne model.
  * Interval je širok i nesimetričan (donja granica oko 0.42), jer test ima samo 9 jedinica vrlo različitog
    sadržaja. To je glavna nesigurnost rezultata i navodi se uz broj.
  * Metrike mjere slaganje sa OSM-om. Dio "lažno pozitivnih" zgrada mogu biti zgrade koje u OSM-u nedostaju; to
    nije provjereno.
* **Dokaz:** `outputs/ortho-training-v3/final/test_evaluated.json`, `test_aggregate_bez_CRF.csv`,
  `seed*/test_results_bez_CRF.json`, `run_manifest.json`, `model_card.md` (preuzeto sa Drive-a 2026-11-30).

## 2026-11-30 · Moguća poboljšanja (za diskusiju i budući rad; ništa nije urađeno)

* **Odluka:** radni model se više ne mijenja. Ovaj unos je materijal za poglavlja o diskusiji i budućem radu.
* **Metodološka napomena:** test je iskorišten. Svako buduće poboljšanje bi se biralo i mjerilo samo na val-u, a
  ponovna ocjena na testu bila bi druga upotreba testa i morala bi se navesti u radu. Glavni rezultat ostaje 0.680.
* Prijedlozi su poredani od najrazumnijeg ka najmanje razumnom (odnos cijene i očekivane koristi).

1. **Korekcija logita za ln(`pos_weight`)** (bez treninga).
   * **Problem koji rješava:** model sistematski precjenjuje rijetke klase. Na testu (seed 42) preciznost / odziv
     za zgrade su 0.652 / 0.770, a za puteve 0.544 / 0.703; predviđena površina je 1.18 i 1.29 OSM površine (na val-u
     1.14–1.16 i 1.09–1.12). `pos_weight` u gubitku (1.0, 4.77, 10.0, 3.31 za background, building, road, water)
     kažnjava propuštene piksele rijetkih klasa više nego lažne, pa gura model u tom smjeru.
   * **Dokaz da pomaže:** na v2 val-u ista korekcija je dala mIoU 0.6044 → 0.6147 i 0.5915 → 0.5984, a predviđena
     površina puteva je pala sa 1.39 na 1.07 OSM površine (seed 42; `analysis/results/v2_val_errors.json`). Na v3
     nije izmjereno.
   * **Cijena:** samo inference na val-u na CPU-u. Korekcija se može upisati u bias zadnjeg sloja, pa bi ONNX model
     za dio B ostao istog oblika i brzine.
2. **Ansambl dva seed-a ili test-time augmentacija (flip, rotacija)** (bez treninga).
   * Uobičajeno daje mali, ali dosljedan dobitak; nije izmjereno.
   * **Cijena:** inference je 2× (ansambl) do 8× (sve rotacije i flip) sporiji, što je za dio B na SPARC-u u
     QEMU-u nepraktično. Ima smisla samo kao val mjerenje u diskusiji.
3. **Trening otporniji na šum u oznakama.**
   * **Dokaz da model uči šum OSM-a:** val loss je najniži u epohi 5 (seed 42, 0.910) i 7 (seed 123, 0.929) i
     zatim raste do 1.038 i 1.050 u epohi 17. Train loss pada sa 1.27 na 0.59, a najbolji val mIoU je u epohi 9
     (`seed*/train_log.csv`). Duži trening zato ne bi pomogao.
   * **Moguće mjere:** jača augmentacija ili gubitak otporan na šum u oznakama. Svaka ideja traži po 2 treninga, a
     dobitak je neizvjestan.
4. **Bolje oznake** (najveći plafon, najviše posla).
   * **Putevi:** širine su pretpostavljene, nisu izmjerene (`road_widths_measured.csv` ne postoji), a road je
     najslabija klasa na val-u (0.351). Mjerenje širina na uzorku puteva po tipu u QGIS-u direktno popravlja oznake.
   * **Zgrade:** ortofoto pokazuje krovove, a OSM osnove zgrada. BF1 zgrada je nizak i na 9 px (test 0.214), a
     analiza v2 je pokazala da to nije jedan zajednički pomak oznaka (2026-11-05).
   * **Cijena:** novi skup (v4) sa promijenjenim val i test maskama, pa sva poređenja kreću ispočetka.
5. **Veći model (SegFormer-B2/B3):** ne preporučuje se. Plafon postavljaju oznake, ne kapacitet modela, a inference
   u dijelu B bi bio znatno sporiji.

* **Provjera umjesto poboljšanja:** ručni pregled ~50 lažno pozitivnih zgrada na **val-u** (ne na testu): koliko su
  stvarne greške modela, a koliko zgrade koje u OSM-u nedostaju. To ne podiže metriku, ali pokazuje koliko je
  preciznost zgrada (0.65) mjera modela, a koliko nepotpunosti OSM-a. Za rad sa slabim nadzorom to je vjerovatno
  vrjednije od dodatnog poena mIoU.

---

## Otvorena ograničenja (za poglavlje o ograničenjima)

* Oznake su iz OSM-a: metrike mjere slaganje sa OSM-om, ne sa terenom.
* Širine puteva su pretpostavljene; nisu izmjerene (`road_widths_measured.csv` ne postoji).
* Vizuelna QGIS ocjena nije urađena, pa je QC prag za slab dokaz o ivicama nekalibrisan.
* Tolerancija pomaka OSM oznaka nije izmjerena ručno; BF1 se izvještava na mreži tolerancija.
* Jedna scena i malo nezavisnih jedinica u val i test: intervali pouzdanosti su široki.
* Treninzi u Colab-u ne bilježe verziju notebooka (nema git commita ni hash-a notebooka u `run_manifest.json`).
* v2 i v3 modeli su ocijenjeni na različitim val skupovima; efekat spajanja klasa nije izolovan.
