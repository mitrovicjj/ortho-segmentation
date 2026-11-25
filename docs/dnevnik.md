# Dnevnik odluka i eksperimenata

Ovdje se bilježi svaka odluka o skupu i treningu i svaka analiza na kojoj se odluka zasniva, hronološki. Svaki
unos ima datum, šta je urađeno ili odlučeno, zašto, brojeve i gdje je dokaz. Brojevi se ne prepisuju iz sjećanja:
dolaze iz fajla koji je naveden kao dokaz, a analize se mogu ponoviti skriptama iz `analysis/` (vidi
`analysis/README.md`). Dnevnik se dopunjuje u istom commitu kao i posao na koji se odnosi.

Oznake: **v2** = `outputs/dataset_v2` (5 klasa), **v3** = `outputs/dataset_v3` (4 klase). Test skup se ne koristi
ni za jednu odluku; do sada nije evaluiran ni za jedan model.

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

---

## Otvorena ograničenja (za poglavlje o ograničenjima)

* Oznake su iz OSM-a: metrike mjere slaganje sa OSM-om, ne sa terenom.
* Širine puteva su pretpostavljene; nisu izmjerene (`road_widths_measured.csv` ne postoji).
* Vizuelna QGIS ocjena nije urađena, pa je QC prag za slab dokaz o ivicama nekalibrisan.
* Tolerancija pomaka OSM oznaka nije izmjerena ručno; BF1 se izvještava na mreži tolerancija.
* Jedna scena i malo nezavisnih jedinica u val i test: intervali pouzdanosti su široki.
