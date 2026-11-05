"""Topologija procesora na Linuxu i izbor jezgara za eksperiment sa hyperthreadingom.

Dva rasporeda za N niti:
  spread  - svaka nit na svom FIZIČKOM jezgru (HT sestra tog jezgra ostaje prazna)
  packed  - niti se pakuju po dvije na isto fizičko jezgro (obje HT niti jezgra)
Razlika između njih, za isti N, mjeri koliko HT stvarno donosi.

Na hibridnim Intel procesorima (P + E jezgra) koriste se samo jezgra sa HT-om (P-jezgra),
da bi oba rasporeda radila na istoj vrsti jezgra.
"""
from __future__ import annotations

import re
from pathlib import Path

SYSFS_CPU = Path("/sys/devices/system/cpu")
PLACEMENTS = ("spread", "packed", "none")


def _read_int(p: Path) -> int | None:
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def read_topology(sysfs: Path = SYSFS_CPU) -> dict[int, tuple[int, int]]:
    """{logički cpu: (paket, fizičko jezgro)} za sve online CPU-ove. Prazno ako sysfs ne postoji."""
    topo = {}
    if not Path(sysfs).is_dir():
        return topo
    for d in Path(sysfs).iterdir():
        m = re.fullmatch(r"cpu(\d+)", d.name)
        if not m:
            continue
        online = _read_int(d / "online")
        if online == 0:                                   # cpu0 često nema fajl 'online' -> smatra se online
            continue
        core, pkg = _read_int(d / "topology" / "core_id"), _read_int(d / "topology" / "physical_package_id")
        if core is None or pkg is None:
            continue
        topo[int(m.group(1))] = (pkg, core)
    return topo


def physical_cores(topo: dict[int, tuple[int, int]]) -> list[list[int]]:
    """Grupe logičkih CPU-ova po fizičkom jezgru, sortirano po (paket, jezgro); unutar grupe sortirano."""
    groups: dict[tuple[int, int], list[int]] = {}
    for cpu, key in topo.items():
        groups.setdefault(key, []).append(cpu)
    return [sorted(groups[k]) for k in sorted(groups)]


def smt_available(topo) -> bool:
    return any(len(c) >= 2 for c in physical_cores(topo))


def cpu_set(topo, placement: str, n: int) -> list[int] | None:
    """Lista logičkih CPU-ova za N niti, ili None ako raspored nije moguć na ovoj mašini.

    'none' vraća None uvijek: bez vezivanja, raspored prepušten operativnom sistemu.
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"nepoznat raspored: {placement!r}")
    if placement == "none" or n < 1:
        return None
    cores = physical_cores(topo)
    smt = [c for c in cores if len(c) >= 2]
    pool = smt if smt else cores                           # hibridni CPU: samo jezgra sa HT-om
    if placement == "spread":
        return [c[0] for c in pool[:n]] if n <= len(pool) else None
    # packed
    if not smt:
        return None
    if n == 1:
        return [smt[0][0]]
    if n % 2 or n // 2 > len(smt):
        return None
    return [cpu for c in smt[: n // 2] for cpu in c[:2]]


def describe(topo) -> dict:
    cores = physical_cores(topo)
    return {"logical_cpus": len(topo), "physical_cores": len(cores),
            "smt_cores": sum(len(c) >= 2 for c in cores), "core_groups": cores}
