"""Sažetak i grafici skaliranja iz jednog ili više CSV-ova koje pravi bench.py.

  speedup(N)    latency režim:    medijana latencije(1) / medijana latencije(N)
                throughput režim: propusnost(N) / propusnost(1)
  efikasnost(N) = speedup(N) / N   (1.0 = idealno linearno skaliranje)

Upotreba:
  python -m zadatak_b.plot zadatak_b/results/bench_x86.csv zadatak_b/results/bench_sparc_qemu.csv \
      --out zadatak_b/results
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

SUMMARY_FIELDS = ["platform_label", "mode", "placement", "threads", "lat_median_ms", "throughput_ips",
                  "cpu_util_pct", "speedup", "efficiency"]


def read_rows(paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Speedup i efikasnost u odnosu na N=1 iste (platforma, režim, raspored). Samo redovi sa status=ok."""
    ok = [r for r in rows if r.get("status") == "ok"]
    groups: dict[tuple, list[dict]] = {}
    for r in ok:
        groups.setdefault((r["platform_label"], r["mode"], r["placement"]), []).append(r)
    out = []
    for (plat, mode, place), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: int(r["threads"]))
        base = next((r for r in rs if int(r["threads"]) == 1), None)
        for r in rs:
            n = int(r["threads"])
            lat, thr = float(r["lat_median_ms"]), float(r["throughput_ips"])
            if base is None:
                sp = float("nan")
            elif mode == "latency":
                sp = float(base["lat_median_ms"]) / lat
            else:
                sp = thr / float(base["throughput_ips"])
            out.append(dict(platform_label=plat, mode=mode, placement=place, threads=n, lat_median_ms=lat,
                            throughput_ips=thr, cpu_util_pct=float(r["cpu_util_pct"]), speedup=sp, efficiency=sp / n))
    return out


def plot(summary: list[dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    series: dict[tuple, list[dict]] = {}
    for s in summary:
        series.setdefault((s["platform_label"], s["mode"], s["placement"]), []).append(s)
    max_n = max((s["threads"] for s in summary), default=1)
    for (plat, mode, place), ss in sorted(series.items()):
        ns = [s["threads"] for s in ss]
        label = f"{plat} / {mode} / {place}"
        axes[0].plot(ns, [s["speedup"] for s in ss], marker="o", label=label)
        axes[1].plot(ns, [s["efficiency"] for s in ss], marker="o", label=label)
        axes[2].plot(ns, [s["cpu_util_pct"] for s in ss], marker="o", label=label)
    axes[0].plot([1, max_n], [1, max_n], "k--", lw=1, label="idealno (linearno)")
    axes[1].axhline(1.0, color="k", ls="--", lw=1)
    for ax, title, ylabel in zip(axes, ("Speedup", "Efikasnost", "CPU iskorišćenost"),
                                 ("S(N)", "S(N) / N", "% (po dodijeljenoj niti)")):
        ax.set_title(title); ax.set_xlabel("broj niti N"); ax.set_ylabel(ylabel)
        ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("zadatak_b/results"))
    a = ap.parse_args(argv)
    summary = summarize(read_rows(a.csv))
    if not summary:
        raise SystemExit("nema redova sa status=ok")
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "scaling_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)
    plot(summary, a.out / "scaling.png")
    print(f"{len(summary)} redova -> {a.out / 'scaling_summary.csv'}, {a.out / 'scaling.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
