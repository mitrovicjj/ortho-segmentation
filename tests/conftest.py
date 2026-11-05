"""Zajednička podešavanja testova.

Testovi označeni sa `data` čitaju stvarni skup. Ako podaci nedostaju, ti testovi PADAJU, da se provjera ne bi
tiho izgubila. Preskaču se samo kad se izričito pokrene `pytest --no-data` (npr. u Colab-u).
"""
from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addoption("--no-data", action="store_true", help="izričito preskoči testove koji čitaju stvarni skup")


def pytest_configure(config):
    config.addinivalue_line("markers", "data: test čita stvarni skup iz data/ ili outputs/dataset_v2/")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--no-data"):
        return
    skip = pytest.mark.skip(reason="izričito preskočeno opcijom --no-data")
    for item in items:
        if item.get_closest_marker("data"):
            item.add_marker(skip)
