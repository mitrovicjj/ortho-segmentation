#!/usr/bin/env bash
# Cijeli Zadatak B na Fedori, redom. Pokreće se iz korijena repozitorijuma, kao običan korisnik
# (sudo se traži samo za korake unutar sparc64 okruženja):
#   bash zadatak_b/scripts/run_all.sh
#
# Preduslovi (vidi zadatak_b/README.md):
#   - zadatak_b/data/model_b1.onnx i zadatak_b/data/onnx_report.json (iz notebooka, sekcija 9)
#   - zadatak_b/data/inputs/ (python -m zadatak_b.prepare_inputs)
#   - x86 Python okruženje: pip install -r zadatak_b/requirements-x86.txt
#   - sparc64 okruženje: sudo bash zadatak_b/scripts/setup_sparc_chroot.sh
#
# Promjenljive (opciono): PY=python3  SPARC_REPS=3  X86_REPS=20
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${PY:-python3}
MODEL=zadatak_b/data/model_b1.onnx
REPORT=zadatak_b/data/onnx_report.json
INPUTS=zadatak_b/data/inputs
RES=zadatak_b/results
X86_REPS=${X86_REPS:-20}
SPARC_REPS=${SPARC_REPS:-3}
SPARC="sudo bash zadatak_b/scripts/in_sparc.sh"
mkdir -p "$RES"

echo "== 1/8 Testovi na x86 =="
$PY -m pytest -x zadatak_b/tests

echo "== 2/8 Testovi na SPARC64 (big-endian) =="
$SPARC python3 -m pytest -x -p no:cacheprovider zadatak_b/tests

echo "== 3/8 Referentni izlazi na x86 =="
$PY -m zadatak_b.infer --model "$MODEL" --onnx-report "$REPORT" --inputs "$INPUTS" \
    --platform-label x86 --out "$RES/outputs_x86"

echo "== 4/8 Izlazi na SPARC64 (ispravna konverzija) i poređenje sa x86 =="
$SPARC python3 -m zadatak_b.infer --model "$MODEL" --onnx-report "$REPORT" --inputs "$INPUTS" \
    --platform-label sparc64-qemu --out "$RES/outputs_sparc"
$PY -m zadatak_b.compare --reference "$RES/outputs_x86" --candidate "$RES/outputs_sparc" \
    --out "$RES/compare_sparc_vs_x86.json"

echo "== 5/8 Demonstracija greške: SPARC64 BEZ konverzije redoslijeda bajtova (očekuje se NE PROLAZI) =="
$SPARC python3 -m zadatak_b.infer --model "$MODEL" --inputs "$INPUTS" --input-format raw-naive --limit 2 \
    --platform-label sparc64-qemu-naive --out "$RES/outputs_sparc_naive"
if $PY -m zadatak_b.compare --reference "$RES/outputs_x86" --candidate "$RES/outputs_sparc_naive" \
        --out "$RES/compare_sparc_naive_vs_x86.json"; then
    echo "NEOČEKIVANO: izlazi bez konverzije se poklapaju sa x86; provjeri da li se zaista radi na big-endian mašini." >&2
    exit 1
fi

echo "== 6/8 Benchmark na x86 (spread vs packed = efekat hyperthreadinga) =="
$PY -m zadatak_b.bench --model "$MODEL" --onnx-report "$REPORT" --inputs "$INPUTS" --platform-label x86 \
    --placements spread packed --reps "$X86_REPS" --out "$RES/bench_x86.csv"

echo "== 7/8 Benchmark u QEMU-u (mjeri emulaciju na ovom x86, NE performanse SPARC hardvera; traje dugo) =="
$SPARC python3 -m zadatak_b.bench --model "$MODEL" --onnx-report "$REPORT" --inputs "$INPUTS" \
    --platform-label sparc64-qemu --placements none --reps "$SPARC_REPS" --warmup 1 --max-inputs 4 \
    --out "$RES/bench_sparc_qemu.csv"

echo "== 8/8 Sažetak i grafici =="
$PY -m zadatak_b.plot "$RES/bench_x86.csv" "$RES/bench_sparc_qemu.csv" --out "$RES"
echo "Gotovo. Rezultati su u $RES/"
