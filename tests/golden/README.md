# Golden vrijednosti

Ovo su zapisane vrijednosti stanja na kojem je urađen prvi puni trening. Refaktorisani kod mora dati iste rezultate.

| Fajl | Izvor | Šta sadrži |
|---|---|---|
| `dataset_v2.json` | `outputs/dataset_v2/` (`manifest.json`, `outputs_hashes.csv`, `leakage_report.json`, `patches.csv`) | hash ulaza, hash skupa po fajlu i direktorijumu, hash maski po splitu, brojevi patcheva |
| `val_metrics.json` | sačuvani izlazi `notebooks/train_eval_dataset_v2.ipynb` | val metrike po seed-u, na onoliko decimala koliko je notebook prikazao |

`dataset_hash` se namjerno ne koristi za poređenje: on uključuje i `manifest.json` sa vremenom kreiranja i
slike iz `figures/`, pa se mijenja i kad su podaci isti.

## Pravila

* Golden vrijednost se ne mijenja da bi test prošao. Ako test pada, prvo se objašnjava zašto.
* Promjena je dozvoljena samo uz namjernu, zapisanu izmjenu skupa. Tada se u istom commitu navodi razlog.
* Vrijednosti u `val_metrics.json` se pooštravaju kad `val_results.json` stigne sa Drive-a.
