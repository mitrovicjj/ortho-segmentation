# Golden vrijednosti

Ovo su zapisane vrijednosti stanja na kojem je urađen prvi puni trening. Refaktorisani kod mora dati iste rezultate.

| Fajl | Izvor | Šta sadrži |
|---|---|---|
| `dataset_v2.json` | `outputs/dataset_v2/` (`manifest.json`, `outputs_hashes.csv`, `leakage_report.json`, `patches.csv`) | hash ulaza, hash skupa po fajlu i direktorijumu, hash maski po splitu, brojevi patcheva |
| `val_metrics.json` | `outputs/training_v2/final/seed*/` (rezultati prvog punog treninga, preuzeti sa Drive-a) | tačne val metrike po seed-u i hash `best.pt` i fajlova sa rezultatima |
| `dataset_v3.json` | `outputs/dataset_v3/`, upisano jednom pri zamrzavanju skriptom `make_dataset_golden.py` | isto kao za v2, plus konfiguracija i hash koda |

`test_dataset_v3.py` poredi v3 sa v2 piksel po piksel: gdje v2 nije ignore, v3 je preslikana v2 klasa; gdje je v2
ignore, v3 je ignore ili background, i background je tačno onoliko piksela koliko je ExG pravilo u v2 isključilo.
Slike, OSM slojevi i poravnanje moraju biti isti kao u v2, a nijedan v2 val patch ne smije biti u v3 testu.

`dataset_hash` se namjerno ne koristi za poređenje: on uključuje i `manifest.json` sa vremenom kreiranja i
slike iz `figures/`, pa se mijenja i kad su podaci isti.

## Pravila

* Golden vrijednost se ne mijenja da bi test prošao. Ako test pada, prvo se objašnjava zašto.
* Promjena je dozvoljena samo uz namjernu, zapisanu izmjenu skupa ili novi trening. Tada se u istom commitu navodi razlog.
* `outputs/` nije u gitu, pa rezultate treninga treba držati u `outputs/training_v2/final/`.
