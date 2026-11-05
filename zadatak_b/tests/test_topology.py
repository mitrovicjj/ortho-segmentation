"""Izbor jezgara za spread/packed na lažnom sysfs-u (radi i bez Linuxa)."""
from pathlib import Path

import pytest

from zadatak_b import topology


def fake_sysfs(root: Path, cpus: dict, offline=()):
    """cpus: {logički cpu: (paket, jezgro)}"""
    for cpu, (pkg, core) in cpus.items():
        d = root / f"cpu{cpu}" / "topology"
        d.mkdir(parents=True)
        (d / "core_id").write_text(f"{core}\n")
        (d / "physical_package_id").write_text(f"{pkg}\n")
        if cpu in offline:
            (root / f"cpu{cpu}" / "online").write_text("0\n")
    (root / "cpufreq").mkdir()                            # ne-cpu folderi se ignorišu
    return root


@pytest.fixture
def intel_4c8t(tmp_path):
    # tipično Intel numerisanje: cpu i i cpu i+4 su HT sestre istog jezgra
    return topology.read_topology(fake_sysfs(tmp_path, {i: (0, i % 4) for i in range(8)}))


@pytest.fixture
def hybrid(tmp_path):
    # 2 P-jezgra sa HT (cpu0-3) + 4 E-jezgra bez HT (cpu4-7)
    cpus = {0: (0, 0), 1: (0, 0), 2: (0, 4), 3: (0, 4), 4: (0, 8), 5: (0, 9), 6: (0, 10), 7: (0, 11)}
    return topology.read_topology(fake_sysfs(tmp_path, cpus))


def test_reads_topology_and_groups_siblings(intel_4c8t):
    assert topology.physical_cores(intel_4c8t) == [[0, 4], [1, 5], [2, 6], [3, 7]]
    assert topology.smt_available(intel_4c8t)


def test_spread_uses_distinct_physical_cores(intel_4c8t):
    assert topology.cpu_set(intel_4c8t, "spread", 4) == [0, 1, 2, 3]
    assert topology.cpu_set(intel_4c8t, "spread", 8) is None, "4 fizička jezgra ne mogu dati 8 niti bez HT-a"


def test_packed_uses_ht_siblings(intel_4c8t):
    assert topology.cpu_set(intel_4c8t, "packed", 1) == [0]
    assert topology.cpu_set(intel_4c8t, "packed", 2) == [0, 4]
    assert topology.cpu_set(intel_4c8t, "packed", 8) == [0, 4, 1, 5, 2, 6, 3, 7]
    assert topology.cpu_set(intel_4c8t, "packed", 3) is None


def test_every_packed_pair_is_one_physical_core(intel_4c8t):
    cpus = topology.cpu_set(intel_4c8t, "packed", 8)
    for a, b in zip(cpus[::2], cpus[1::2]):
        assert intel_4c8t[a] == intel_4c8t[b]


def test_hybrid_uses_only_smt_cores_for_both_placements(hybrid):
    assert topology.cpu_set(hybrid, "spread", 2) == [0, 2]
    assert topology.cpu_set(hybrid, "spread", 4) is None, "spread ne smije miješati P i E jezgra"
    assert topology.cpu_set(hybrid, "packed", 4) == [0, 1, 2, 3]


def test_offline_cpus_ignored(tmp_path):
    topo = topology.read_topology(fake_sysfs(tmp_path, {0: (0, 0), 1: (0, 1), 2: (0, 0), 3: (0, 1)}, offline={3}))
    assert sorted(topo) == [0, 1, 2]


def test_none_placement_and_missing_sysfs(tmp_path, intel_4c8t):
    assert topology.cpu_set(intel_4c8t, "none", 4) is None
    assert topology.read_topology(tmp_path / "nema") == {}
    with pytest.raises(ValueError):
        topology.cpu_set(intel_4c8t, "random", 2)
