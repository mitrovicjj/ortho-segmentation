"""Benchmark: jedna konfiguracija u procesu, cijeli tok kroz podprocese, i sažetak speedup-a."""
import csv

import pytest

from zadatak_b import bench, plot


@pytest.mark.parametrize("mode,threads", [("latency", 1), ("latency", 2), ("throughput", 2)])
def test_run_config_measures_sane_numbers(tiny_model, tiny_inputs, mode, threads):
    inputs, _ = tiny_inputs
    r = bench.run_config(dict(model=str(tiny_model), inputs=str(inputs), mode=mode, threads=threads, cpus=None,
                              reps=3, warmup=1, spin=False, input_format="npy", max_inputs=None))
    assert r["status"] == "ok"
    assert r["images"] == (3 if mode == "latency" else 3 * threads)
    assert 0 < r["lat_min_ms"] <= r["lat_median_ms"] <= r["lat_p95_ms"]
    assert r["throughput_ips"] > 0 and r["wall_s"] > 0 and r["cpu_s"] >= 0


def test_main_runs_each_config_in_subprocess_and_writes_csv(tmp_path, tiny_model, tiny_inputs):
    inputs, _ = tiny_inputs
    out = tmp_path / "bench.csv"
    code = bench.main(["--model", str(tiny_model), "--inputs", str(inputs), "--platform-label", "test",
                       "--threads", "1", "2", "--placements", "none", "--reps", "2", "--warmup", "0", "--out", str(out)])
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert code == 0, [r["note"] for r in rows if r["status"] != "ok"]
    assert len(rows) == 4 and all(r["status"] == "ok" for r in rows)
    assert set(rows[0]) == set(bench.FIELDS)
    assert all(r["model_sha256"] and r["inputs_manifest_sha256"] and r["onnxruntime"] for r in rows)
    assert (tmp_path / "bench.env.json").is_file()


def test_bench_reports_child_errors(tmp_path, tiny_model, tiny_inputs):
    inputs, _ = tiny_inputs
    out = tmp_path / "bench.csv"
    code = bench.main(["--model", str(tiny_model), "--inputs", str(inputs), "--platform-label", "test",
                       "--input-format", "raw", "--threads", "1", "--modes", "latency", "--reps", "1",
                       "--warmup", "0", "--out", str(out)])
    assert code == 0                                      # kontrola: ispravna konfiguracija prolazi
    for f in inputs.glob("*.bin"):
        f.write_bytes(b"\x00")                            # pokvareni ulazi -> greška u djetetu mora se vidjeti
    code = bench.main(["--model", str(tiny_model), "--inputs", str(inputs), "--platform-label", "test",
                       "--input-format", "raw", "--threads", "1", "--modes", "latency", "--reps", "1",
                       "--warmup", "0", "--out", str(out)])
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert code == 1 and rows[0]["status"] == "error" and "hash" in rows[0]["note"]


def test_summarize_speedup_and_efficiency():
    def row(mode, n, lat, thr, place="spread"):
        return dict(platform_label="x86", mode=mode, placement=place, threads=str(n), status="ok",
                    lat_median_ms=str(lat), throughput_ips=str(thr), cpu_util_pct="90")
    rows = [row("latency", 1, 100, 10), row("latency", 2, 50, 20), row("latency", 4, 40, 25),
            row("throughput", 1, 100, 10), row("throughput", 4, 120, 30),
            dict(row("latency", 8, 1, 1), status="skipped")]
    s = {(r["mode"], r["threads"]): r for r in plot.summarize(rows)}
    assert (("latency", 8) not in s), "preskočene konfiguracije ne ulaze u sažetak"
    assert s[("latency", 2)]["speedup"] == pytest.approx(2.0) and s[("latency", 2)]["efficiency"] == pytest.approx(1.0)
    assert s[("latency", 4)]["speedup"] == pytest.approx(2.5) and s[("latency", 4)]["efficiency"] == pytest.approx(0.625)
    assert s[("throughput", 4)]["speedup"] == pytest.approx(3.0)
