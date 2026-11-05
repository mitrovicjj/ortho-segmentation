"""Mjerenje skaliranja inference-a sa 1, 2, 4, 8 niti (isti kod na x86 i na SPARC64 u QEMU-u).

Dva režima:
  latency     jedna inferenca podijeljena na N niti (ONNX Runtime intra_op_num_threads = N)
              -> latencija po slici
  throughput  N nezavisnih inferenci istovremeno, svaka sa 1 niti (N Python niti, dijeljena sesija)
              -> propusnost (slika/s)
Rasporedi niti (samo Linux, vidi topology.py): spread, packed, none.

Svaka konfiguracija se pokreće u ZASEBNOM procesu: vezivanje za jezgra se postavlja prije učitavanja
ONNX Runtime-a, a thread pool i keš iz prethodne konfiguracije ne utiču na sljedeću.

CPU iskorišćenost = CPU vrijeme procesa / zidno vrijeme / N. Spinning niti ONNX Runtime-a je
podrazumijevano isključen; inače niti koje aktivno čekaju izgledaju kao 100% zauzete.

Upotreba:
  python -m zadatak_b.bench --model zadatak_b/data/model_b1.onnx --platform-label x86 \
      --placements spread packed --out zadatak_b/results/bench_x86.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import common, topology

RESULT_PREFIX = "BENCH_RESULT "
REPO_ROOT = Path(__file__).resolve().parent.parent
MODES = ("latency", "throughput")
FIELDS = ["platform_label", "machine", "byteorder", "mode", "placement", "threads", "cpus", "status", "note",
          "reps_per_thread", "images", "warmup", "lat_median_ms", "lat_p95_ms", "lat_mean_ms", "lat_min_ms",
          "throughput_ips", "wall_s", "cpu_s", "busy_cores", "cpu_util_pct", "spin", "input_format",
          "onnxruntime", "numpy", "python", "model_sha256", "inputs_manifest_sha256", "selection_seed",
          "created_utc"]


def make_session(model_path, intra_threads: int, spin: bool):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def _percentile(xs, q):
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def run_config(cfg: dict) -> dict:
    """Jedna konfiguracija, u tekućem procesu. cfg: model, inputs, mode, threads, cpus, reps, warmup, spin, input_format."""
    if cfg.get("cpus"):
        os.sched_setaffinity(0, cfg["cpus"])               # prije kreiranja niti: nove niti nasljeđuju masku
    import numpy as np
    import onnxruntime as ort

    manifest, _ = common.load_inputs_manifest(cfg["inputs"])
    items = manifest["items"][: cfg.get("max_inputs") or None]
    xs = [common.load_input(cfg["inputs"], it, cfg["input_format"]) for it in items]
    assert all(x.dtype.isnative and x.flags.c_contiguous for x in xs), "ulaz mora biti nativan i C-kontinualan"

    n, reps, warmup = cfg["threads"], cfg["reps"], cfg["warmup"]
    sess = make_session(cfg["model"], n if cfg["mode"] == "latency" else 1, cfg["spin"])
    name = sess.get_inputs()[0].name
    for i in range(warmup):
        sess.run(None, {name: xs[i % len(xs)]})

    if cfg["mode"] == "latency":
        times = []
        c0, w0 = time.process_time(), time.perf_counter()
        for i in range(reps):
            t = time.perf_counter()
            sess.run(None, {name: xs[i % len(xs)]})
            times.append(time.perf_counter() - t)
        wall, cpu = time.perf_counter() - w0, time.process_time() - c0
        images = reps
    else:
        per_thread = [[] for _ in range(n)]
        errors = []
        barrier = threading.Barrier(n + 1)

        def worker(k):
            try:
                barrier.wait()
                for j in range(reps):
                    t = time.perf_counter()
                    sess.run(None, {name: xs[(k * reps + j) % len(xs)]})
                    per_thread[k].append(time.perf_counter() - t)
            except Exception as e:                          # greška u niti ne smije proći neprimijećeno
                errors.append(f"{type(e).__name__}: {e}")

        ths = [threading.Thread(target=worker, args=(k,)) for k in range(n)]
        for t in ths:
            t.start()
        barrier.wait()
        c0, w0 = time.process_time(), time.perf_counter()
        for t in ths:
            t.join()
        wall, cpu = time.perf_counter() - w0, time.process_time() - c0
        if errors:
            raise RuntimeError(errors[0])
        times = [x for lst in per_thread for x in lst]
        images = n * reps

    busy = cpu / wall if wall > 0 else float("nan")
    return dict(status="ok", note="", reps_per_thread=reps, images=images, warmup=warmup,
                lat_median_ms=1e3 * statistics.median(times), lat_p95_ms=1e3 * _percentile(times, 0.95),
                lat_mean_ms=1e3 * statistics.fmean(times), lat_min_ms=1e3 * min(times),
                throughput_ips=images / wall, wall_s=wall, cpu_s=cpu, busy_cores=busy,
                cpu_util_pct=100.0 * busy / n, onnxruntime=ort.__version__, numpy=np.__version__)


def _run_child(cfg: dict, timeout: float | None) -> dict:
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    try:
        p = subprocess.run([sys.executable, "-m", "zadatak_b.bench", "--child", json.dumps(cfg)], cwd=str(REPO_ROOT),
                           env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(status="error", note=f"timeout poslije {timeout} s")
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["bez izlaza"]
    return dict(status="error", note=f"exit {p.returncode}: {tail[0][:300]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--model", type=Path, default=Path("zadatak_b/data/model_b1.onnx"))
    ap.add_argument("--onnx-report", type=Path, help="onnx_report.json iz notebooka (provjera hasha modela)")
    ap.add_argument("--inputs", type=Path, default=Path("zadatak_b/data/inputs"))
    ap.add_argument("--input-format", choices=("npy", "raw"), default="npy")
    ap.add_argument("--platform-label", required=False, help="npr. x86 ili sparc64-qemu")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--placements", nargs="+", choices=topology.PLACEMENTS, default=["none"])
    ap.add_argument("--reps", type=int, default=20, help="broj mjerenih inferenci (po niti u throughput režimu)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-inputs", type=int, default=None, help="koristi samo prvih K ulaza (štedi memoriju/vrijeme)")
    ap.add_argument("--spin", action="store_true", help="uključi spinning niti ONNX Runtime-a")
    ap.add_argument("--timeout", type=float, default=None, help="max sekundi po konfiguraciji")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.child:                                             # dijete: jedna konfiguracija, rezultat na stdout
        try:
            res = run_config(json.loads(a.child))
        except Exception as e:
            res = dict(status="error", note=f"{type(e).__name__}: {str(e)[:300]}")
        print(RESULT_PREFIX + json.dumps(res), flush=True)
        return 0

    if not a.platform_label or not a.out:
        ap.error("--platform-label i --out su obavezni")
    if a.reps < 1 or a.warmup < 0:
        ap.error("--reps mora biti >= 1, --warmup >= 0")
    model = common.model_info(a.model, a.onnx_report)
    manifest, manifest_sha = common.load_inputs_manifest(a.inputs)
    topo = topology.read_topology()
    if any(p != "none" for p in a.placements) and not topo:
        ap.error("spread/packed traže Linux sa /sys/devices/system/cpu; koristi --placements none")
    env = common.env_info()
    env.update(topology=topology.describe(topo), model=model, inputs_manifest_sha256=manifest_sha,
               args={k: str(v) for k, v in vars(a).items() if k != "child"})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    common.write_json(env, a.out.with_suffix(".env.json"))

    base = dict(platform_label=a.platform_label, machine=env["machine"], byteorder=env["byteorder"],
                spin=a.spin, input_format=a.input_format, python=env["python"], model_sha256=model["model_sha256"],
                inputs_manifest_sha256=manifest_sha, selection_seed=manifest.get("selection_seed"))
    rows = []
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for placement in a.placements:
            for mode in a.modes:
                for n in a.threads:
                    cpus = topology.cpu_set(topo, placement, n)
                    row = dict(base, mode=mode, placement=placement, threads=n,
                               cpus=" ".join(map(str, cpus)) if cpus else "", created_utc=common.utc_now())
                    if placement != "none" and cpus is None:
                        row.update(status="skipped", note=f"raspored '{placement}' sa {n} niti nije moguć na ovom CPU-u")
                    else:
                        cfg = dict(model=str(a.model.resolve()), inputs=str(a.inputs.resolve()), mode=mode, threads=n,
                                   cpus=cpus, reps=a.reps, warmup=a.warmup, spin=a.spin, input_format=a.input_format,
                                   max_inputs=a.max_inputs)
                        row.update(_run_child(cfg, a.timeout))
                    rows.append(row)
                    w.writerow(row)
                    f.flush()
                    msg = (f"{row['lat_median_ms']:9.1f} ms  {row['throughput_ips']:7.2f} img/s  CPU {row['cpu_util_pct']:5.1f}%"
                           if row["status"] == "ok" else f"{row['status']}: {row['note']}")
                    print(f"[{a.platform_label}] {placement:6s} {mode:10s} N={n}: {msg}", flush=True)
    bad = [r for r in rows if r["status"] == "error"]
    print(f"{len(rows)} konfiguracija -> {a.out}" + (f"  ({len(bad)} sa greškom)" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
