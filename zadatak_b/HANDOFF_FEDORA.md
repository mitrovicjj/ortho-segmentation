# Handoff: Zadatak B na Fedori

Za Claude agenta koji nastavlja Zadatak B na Fedori. Napisano 2026-12-15 na Windows mašini, na grani
`refactor/src-tests` (posljednji commit `53ed89a`). Korisnica čita isti fajl.

## 1. O čemu se radi (pročitaj prije bilo čega)

Zadatak B prenosi inference radnog ONNX modela na SPARC64 i mjeri skaliranje sa 1, 2, 4 i 8 niti.
Pravog SPARC hardvera nema, pa je zadatak 2026-11-05 preformulisan:

| Šta | Kako | Šta se tvrdi u radu |
|---|---|---|
| Prenos na SPARC64 | Debian sparc64 chroot, `qemu-user-static`, Debian paket `python3-onnxruntime` | inference radi na big-endian arhitekturi i daje iste maske kao x86 |
| Redoslijed bajtova | `zadatak_b/endian.py`, namjerni pokušaj bez konverzije | bez eksplicitne konverzije izlazi su pogrešni |
| Skaliranje i hyperthreading | `bench.py` na x86 Fedori, bez virtuelizacije; `spread` (nit po fizičkom jezgru) naspram `packed` (dvije niti po jezgru) | stvarni brojevi za x86 |
| Vremena iz QEMU-a | isti `bench.py` u chroot-u | samo "trošak emulacije" |
| SPARC CMT (T8) | literatura | **ne** tvrdi se da je izmjereno |

**Nikad ne predstavljaj vremena iz QEMU-a kao performanse SPARC-a.** QEMU ne modeluje mikroarhitekturu T8,
a u user režimu je svaka SPARC nit obična x86 nit.

## 2. Pravila koja važe

* `CLAUDE.md`: ovo je faza pregleda. **Ništa ne pokreći i ne mijenjaj bez odobrenja korisnice.** Prije
  svakog koraka reci šta ćeš uraditi i sačekaj potvrdu. Commit i push samo kad ona kaže.
* Test skup (`split == "test"`) se u Zadatku B ne čita. Ulazi su isključivo iz val skupa
  (`prepare_inputs.py` to provjerava).
* Svaki rezultat i odluka idu u `docs/dnevnik.md` u istom commitu kao i posao: datum, šta, zašto, brojevi,
  gdje je dokaz. Brojevi se prepisuju iz fajla, nikad iz glave ili iz chata.
* Testovi se ne slabe da bi prošli. Ako test pada, objasni zašto.
* Testovi Zadatka B su u `zadatak_b/tests/` (ne u korijenskom `tests/`):
  `python -m pytest -x zadatak_b/tests`. Prije commita pokreni i `pytest -x tests/`.
* Korisnica piše ijekavicom i nema iskustva sa emulacijom, redoslijedom bajtova i nitima procesora: kratko
  objasni pojam, pa daj konkretan korak.
* **sudo:** agent ne može i ne smije da unosi lozinku. Svaku `sudo` komandu daj korisnici da je pokrene u
  svom terminalu i sačekaj izlaz. Ne predlaži `NOPASSWD` pravilo za skripte u repozitorijumu (svako ko može
  da izmijeni skriptu dobio bi root).

## 3. Stanje

**Kod** (`zadatak_b/`): kompletan, opisan u `zadatak_b/README.md`. Python testovi su prošli na Windowsu
(37 testova, commit `e601d5a`). **Skripte za Fedoru i QEMU nikad nisu pokrenute.** Jedina izmjena od tada:
`compare.py` broji 4 klase (`53ed89a`).

**Radni model** (odluka 2026-11-30, `docs/dnevnik.md`): v3, tvrde maske, seed 42, bez CRF-a.

| | |
|---|---|
| fajl | `outputs/ortho-training-v3/final/model_b1.onnx` (55 MB) |
| sha256 | `a63d3b959e42c16427c88b788218fb153a0a9a58c53d39c0983d337e14041fa3` |
| izvještaj | `outputs/ortho-training-v3/final/onnx_report.json` (`ok: true`, PyTorch naspram ORT max \|Δ\| 4.8e-6) |
| ulaz | `image`: float32 `[1, 3, 640, 640]`, RGB u [0, 1]; ImageNet normalizacija je u grafu |
| izlaz | `logits`: float32 `[1, 4, 640, 640]`; 0 background (uključuje vegetaciju), 1 building, 2 road, 3 water |

Klase u `CLAUDE.md` (5 klasa) opisuju stari v2 skup; radni model ima 4. Test je za ovaj model evaluiran
jednom (2026-11-30) i model se više ne mijenja.

**Podaci:** `outputs/dataset_v3` (val 205 patcheva, test 242). `outputs/` je u `.gitignore`, pa ni model ni
skup nisu na GitHub-u.

## 4. Šta korisnica treba da prenese prije nego što počneš

Provjeri da je ovo urađeno; ako nije, reci joj tačno šta fali.

1. **Kod:** grana `refactor/src-tests` mora biti pushovana sa Windowsa, pa na Fedori `git clone` i
   `git checkout refactor/src-tests`. (Na `origin/main` nema `zadatak_b/`.)
2. **Folder `zadatak_b/data/`** (u `.gitignore`, prenosi se ručno, npr. USB ili `scp`), sa sadržajem:
   * `model_b1.onnx` i `onnx_report.json` iz `outputs/ortho-training-v3/final/`;
   * `inputs/`: 20 val ulaza. Najlakše ih je napraviti na Windowsu, gdje je skup:
     `python -m zadatak_b.prepare_inputs --data-root outputs/dataset_v3 --n 20 --seed 0`
     (oko 200 MB). Napomena: podrazumijevani `--data-root` u kodu je još `dataset_v2`, zato se navodi
     eksplicitno.

Provjera na Fedori (smiješ je pokrenuti, samo čita):
`sha256sum zadatak_b/data/model_b1.onnx` mora dati hash iz tabele iznad, a `zadatak_b/data/inputs/manifest.json`
mora imati `"split": "val"` i `"n": 20`.

## 5. Koraci

Svaki korak: predloži, sačekaj potvrdu, pokreni, pokaži rezultat. Ne idi dalje ako korak nije prošao.

**K1. Upoznaj mašinu.** `lscpu`, `cat /etc/fedora-release`, `python3 --version`. Javi korisnici:
* broj fizičkih jezgara i `Thread(s) per core` (mora biti 2, inače nema HT eksperimenta);
* da li je procesor hibridni (P i E jezgra). `topology.py` tada koristi samo jezgra sa HT-om, pa `spread`
  sa 8 niti traži 8 takvih jezgara; inače se ta konfiguracija bilježi kao `skipped`, što je ispravno.

**K2. x86 Python okruženje.**
`python3 -m venv .venv-b` pa `.venv-b/bin/pip install -r zadatak_b/requirements-x86.txt`.
Ako pip ne nađe `onnxruntime==1.23.2` za verziju Pythona na Fedori (npr. 3.14), napravi venv sa starijim
Pythonom (`sudo dnf install python3.13`, korisnica pokreće) umjesto da mijenjaš verziju onnxruntime-a.

**K3. Testovi na x86.** `.venv-b/bin/python -m pytest -x zadatak_b/tests`. Svi moraju proći.

**K4. SPARC okruženje** (korisnica pokreće): `sudo bash zadatak_b/scripts/setup_sparc_chroot.sh`.
Na kraju mora ispisati `sparc64 big`, verziju numpy-ja i verziju onnxruntime-a.
Mjesta gdje skripta najvjerovatnije zapne (nije nikad pokrenuta):
* naziv keyring fajla u paketu `debian-ports-archive-keyring` (`.gpg` ili `.pgp`);
* registracija binfmt-a (`ls /proc/sys/fs/binfmt_misc/` mora sadržati sparc64);
* `debootstrap --second-stage` pod emulacijom (traje);
* paket koji je u debian-ports trenutno samo u suite-u `unreleased`.
Popravi skriptu, ne zaobilazi korak ručno, i zapiši popravku u commit.

**K5. Ista verzija onnxruntime-a na obje strane.** Ako chroot ima drugu verziju od 1.23.2, promijeni pin u
`zadatak_b/requirements-x86.txt` na tu verziju, reinstaliraj i ponovi K3. Zapiši obje verzije u dnevnik.

**K6. Testovi na SPARC64** (korisnica pokreće):
`sudo bash zadatak_b/scripts/in_sparc.sh python3 -m pytest -x -p no:cacheprovider zadatak_b/tests`.
Ovo je prva stvarna provjera koda na big-endian mašini. Ako pada test iz `test_endian.py` ili
`test_infer_compare.py`, to je nalaz, ne smetnja: istraži uzrok prije bilo kakve izmjene.

**K7. Cijeli tok** (korisnica pokreće, u `tmux`-u jer QEMU benchmark traje satima):
`PY=.venv-b/bin/python bash zadatak_b/scripts/run_all.sh`.
Prije toga predloži joj: zatvoriti ostale programe, laptop na struji, i (njena odluka)
`sudo cpupower frequency-set -g performance`. Očekivano:
* `compare_sparc_vs_x86.json`: `OK` (max \|Δlogit\| ≤ 1e-2, slaganje argmax-a ≥ 0.999);
* `compare_sparc_naive_vs_x86.json`: `NE PROLAZI` (namjerno); skripta staje ako ovo prođe;
* `bench_x86.csv`, `bench_sparc_qemu.csv`, `scaling_summary.csv`, `scaling.png`.

`infer.py` odbija da prepiše postojeće izlaze; folder `zadatak_b/results/outputs_*` briši samo uz pristanak.

**K8. Provjeri rezultate prije pisanja.**
* Redovi sa `status=error` u CSV-ovima: uzrok mora biti objašnjen.
* Da li je `packed` sa N niti sporiji od `spread` sa N niti (očekivano, jer HT niti dijele jezgro), i za koliko.
* CPU iskorišćenost: spinning je isključen, pa vrijednosti ispod 100% znače stvarno čekanje.
* Ako je max \|Δlogit\| između SPARC-a i x86 veći od ~1e-4, a slaganje argmax-a i dalje ≥ 0.999, to je
  očekivano (drugi redoslijed sabiranja u generičkim kernelima). Navedi broj u dnevniku.

**K9. Dokumentacija i commit** (tek kad korisnica odobri):
* unos u `docs/dnevnik.md`: datum, procesor (iz `*.env.json`), verzije onnxruntime-a na obje strane, glavni
  brojevi iz `compare_*.json` i `scaling_summary.csv`, putanje do fajlova;
* u `zadatak_b/README.md` zamijeni rečenicu "Status: ... još nije pokretan" stvarnim stanjem;
* u git idu CSV, JSON, PNG i `*.env.json` iz `zadatak_b/results/`; folderi `outputs_*` ne idu
  (već su u `zadatak_b/.gitignore`);
* prije commita `python -m pytest -x zadatak_b/tests` i `pytest -x tests/`.

## 6. Sitne neusklađenosti u kodu (ne blokiraju; popravi samo uz odobrenje)

* `prepare_inputs.py`: podrazumijevani `--data-root` je `outputs/dataset_v2`, a radni skup je `dataset_v3`.
* `compare.py`: `n_classes=4` je konstanta; sigurnije je uzeti broj kanala iz oblika logita (`a.shape[1]`).
  Služi samo za brojanje piksela po klasi, pa ne utiče na prolaz/pad.
* Komentari i README pominju 5 kanala ili notebook za v2 (`infer.py` docstring, `README.md` korak 1).
  Model za Zadatak B pravi `notebooks/train_eval_dataset_v3.ipynb`, sekcija 9.
* Test modeli u `tests/conftest.py` imaju 5 izlaznih kanala; to je namjerno nezavisno od pravog modela i ne
  treba mijenjati.

## 7. Šta ne raditi

* Ne pokretati trening ni ponovni izvoz modela (trening je samo u Colab-u; model je zamrznut).
* Ne čitati test skup i ne računati mIoU u Zadatku B; poredi se samo SPARC naspram x86.
* Ne kompajlirati onnxruntime ručno i ne prelaziti na system režim QEMU-a: Debian paket je dovoljan.
* Ne tvrditi u dnevniku ili radu da QEMU pokazuje skaliranje SPARC T8 jezgra.
