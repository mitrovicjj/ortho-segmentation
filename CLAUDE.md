# ortho-segmentation

Master projekat: višeklasna semantička segmentacija RGB ortofotografije
(10 cm/px, patchevi 640x640) sa slabim nadzorom iz OpenStreetMap-a.
Zadatak A: pipeline podataka, trening SegFormer-a, evaluacija, ONNX eksport.
Zadatak B: prenos inference-a na SPARC64 (QEMU) preko ONNX Runtime-a.

## Klase
0 background, 1 building, 2 vegetation, 3 road, 4 water.
Prioritet rasterizacije: water > building > road > vegetation > background.

## Pravila
- Ovo je faza pregleda. Ne mijenjaj ništa i ne pokreći ništa bez mog odobrenja.
- Ne primjenjuj label smoothing. Val/test maske se nikad ne mijenjaju.
- Split se radi odmah poslije patchinga, prije bilo kakvog čišćenja, i čuva se u fajl.
- Test skup se ne koristi za izbor konfiguracije; koristi se samo jednom na kraju.
- Svaka odluka o čišćenju mora imati razlog i metriku u cleaning_decisions.csv.
- Patchevi se ne brišu bez zapisa o razlogu. Preferiraj težinu uzorka ili ignore regiju.
- Stabilan patch_id: heksagon + koordinate, nikad redni broj.
- Seed, verzije biblioteka, CRS i hash ulaza se loguju uz svaki izlaz.
- Svaki korak pipeline-a ima test u tests/ koji pada ako nešto nije u redu.
- Ne slabi testove da bi prošli; ako test pada, objasni zašto.

## Komande
- Testovi: `pytest -x tests/` (pokreni prije svakog commita)
- Pipeline: `python -m src.pipeline <korak>`

## Struktura
- docs/master.pdf — draft master rada
- notebooks/ — stari notebooki, samo za referencu
- src/ — logika pipeline-a (funkcije, ne ćelije)
- notebooks/ — novi notebooki, po jedan za svaki korak
- outputs/ — CSV, JSON, slike, checkpointi