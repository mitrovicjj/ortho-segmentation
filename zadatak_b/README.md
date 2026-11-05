# Zadatak B: inference na SPARC64 (QEMU) i skaliranje niti

Isti ONNX model iz Zadatka A pokreće se na dvije platforme:

* **x86 (Fedora, bez virtuelizacije)**: referentni izlazi i stvarna mjerenja skaliranja sa 1, 2, 4 i 8 niti,
  uključujući efekat hyperthreadinga;
* **SPARC64 (Debian sparc64 u QEMU user režimu)**: isti `onnxruntime`, ali na big-endian arhitekturi.

## Šta se tvrdi, a šta ne

| Mjeri se i tvrdi | Ne tvrdi se |
|---|---|
| Inference radi na SPARC64 i daje iste maske kao na x86 (provjerava `compare.py`) | da su vremena iz QEMU-a performanse SPARC hardvera |
| Bez eksplicitne konverzije redoslijeda bajtova izlazi su pogrešni (demonstracija) | da QEMU pokazuje ponašanje CMT niti SPARC T8 jezgra |
| Skaliranje 1/2/4/8 niti na x86 i koliko donosi HT (`spread` naspram `packed`) | |
| Koliko je emulacija sporija od x86 (trošak emulacije) | |

QEMU prevodi SPARC instrukcije u x86 instrukcije, ali ne modeluje mikroarhitekturu T8 (niti po jezgru,
keševe, memoriju). U user režimu svaka SPARC nit je obična nit na x86 procesoru, pa kriva skaliranja iz
QEMU-a prati x86 procesor na kom emulator radi. Poređenje sa SPARC CMT modelom se zato obrađuje u radu
na osnovu literature.

## Struktura

| Fajl | Gdje radi | Šta radi |
|---|---|---|
| `prepare_inputs.py` | x86 (i Windows) | bira N patcheva **samo iz val skupa**, pravi `.npy` i sirove `.bin` ulaze + manifest sa hashevima |
| `endian.py` | svuda | eksplicitna konverzija redoslijeda bajtova |
| `infer.py` | x86 i SPARC | izlazi modela za poređenje; uvijek ih snima kao little-endian |
| `compare.py` | x86 | poredi izlaze dvije platforme; izlazni kod 1 ako ne prolazi |
| `bench.py` | x86 i SPARC | latencija, propusnost, CPU iskorišćenost za 1/2/4/8 niti; svaka konfiguracija u svom procesu |
| `topology.py` | Linux | bira jezgra za `spread` (svaka nit na svom fizičkom jezgru) i `packed` (dvije niti po jezgru, HT) |
| `plot.py` | x86 | speedup, efikasnost, CPU iskorišćenost: `scaling_summary.csv`, `scaling.png` |
| `scripts/setup_sparc_chroot.sh` | Fedora | jednom: instalira QEMU i pravi Debian sparc64 okruženje sa `python3-onnxruntime` |
| `scripts/in_sparc.sh` | Fedora | pokreće komandu unutar sparc64 okruženja |
| `scripts/run_all.sh` | Fedora | cijeli tok, redom |
| `tests/` | x86 i SPARC | testovi za svaki korak (isti testovi se pokreću i na big-endian mašini) |

`bench.py`, `infer.py`, `endian.py`, `common.py` i `topology.py` koriste samo numpy i onnxruntime,
jer na SPARC-u nema PyTorch-a.

## Koraci

### 1. Model (kad je finalni model izabran)

Notebook `notebooks/train_eval_dataset_v2.ipynb`, sekcija 9, već pravi i verifikuje ONNX model. Iz
`RESULTS_ROOT` (Drive: `ortho-training-v2/final/`) kopiraj u `zadatak_b/data/`:

* `model_b1.onnx`
* `onnx_report.json` (služi da se provjeri da je to baš onaj verifikovani fajl)

### 2. Ulazi (može odmah, i na Windowsu; treba samo numpy)

```bash
python -m zadatak_b.prepare_inputs --data-root outputs/dataset_v2 --n 20 --seed 0
```

Uzima se 20 val patcheva; test skup se nikad ne čita. Da bi isti ulazi bili na Fedori, prenesi
`zadatak_b/data/` na Fedoru zajedno sa modelom (folder `data/` je u `.gitignore`).

### 3. Fedora: Python okruženje za x86

```bash
python3 -m venv .venv-b
```

```bash
.venv-b/bin/pip install -r zadatak_b/requirements-x86.txt
```

`onnxruntime` je zaključan na 1.23.2, istu verziju koju Debian ima za sparc64 (provjereno 2026-11-05).
Ako `setup_sparc_chroot.sh` na kraju ispiše drugu verziju, uskladi `requirements-x86.txt`.

### 4. Fedora: SPARC64 okruženje (jednom)

```bash
sudo bash zadatak_b/scripts/setup_sparc_chroot.sh
```

Na kraju mora ispisati `sparc64 big` i verziju onnxruntime-a. Druga faza instalacije radi emulirano,
pa traje.

### 5. Fedora: sve ostalo

```bash
PY=.venv-b/bin/python bash zadatak_b/scripts/run_all.sh
```

Redom: testovi na x86, testovi na SPARC64, referentni izlazi na x86, izlazi na SPARC64 i poređenje,
demonstracija greške bez konverzije, benchmark na x86, benchmark u QEMU-u, grafici. Benchmark u QEMU-u
može trajati satima; pusti ga preko noći.

Prije mjerenja na x86 preporučuje se zatvoriti ostale programe i uključiti `performance` režim procesora;
`bench.py` u `*.env.json` bilježi koji je režim bio aktivan.

## Rezultati (`zadatak_b/results/`)

| Fajl | Sadržaj |
|---|---|
| `compare_sparc_vs_x86.json` | max/srednja razlika logita, slaganje argmax-a po patchu |
| `compare_sparc_naive_vs_x86.json` | isto, bez konverzije bajtova (mora ne proći) |
| `bench_x86.csv`, `bench_sparc_qemu.csv` | jedna konfiguracija po redu: latencija (medijana, p95), propusnost, CPU |
| `*.env.json` | verzije, procesor, topologija, hash modela i ulaza |
| `scaling_summary.csv`, `scaling.png` | speedup i efikasnost u odnosu na 1 nit |

Svaki rezultat nosi hash modela, hash manifesta ulaza i seed izbora patcheva; manifest ulaza nosi CRS,
seed dataseta i hash ulaznog rastera.

## Napomene

* **Zašto eksplicitna konverzija.** `np.load` na SPARC-u vraća little-endian niz onako kako je zapisan.
  numpy ga ispravno prikazuje, ali ONNX Runtime čita sirovu memoriju i računao bi nad pogrešnim
  brojevima, bez ikakve greške. Zato se svaki ulaz prije inference-a pretvara u nativni redoslijed
  (`endian.to_native`), a svaki izlaz se na disk piše kao little-endian.
* **Spinning.** Niti ONNX Runtime-a podrazumijevano aktivno čekaju posao (spinning), pa bi CPU
  iskorišćenost uvijek izgledala kao 100%. U mjerenjima je to isključeno; `--spin` ga uključuje.
* **Ponovno pokretanje.** `infer.py` i `prepare_inputs.py` odbijaju da prepišu postojeće izlaze; obriši
  odgovarajući folder ručno ako zaista želiš ponovo.
* **Testovi:** `python -m pytest -x zadatak_b/tests` (nisu u korijenskom `tests/`, jer je Zadatak B
  izdvojen u ovaj folder).
* **Status:** kod je napisan na Windowsu i još **nije pokretan**. Skripte za Fedoru i QEMU nisu
  isprobane; prvo pokreni testove, pa korake redom.
