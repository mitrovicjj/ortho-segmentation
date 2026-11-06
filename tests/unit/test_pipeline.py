"""Komanda `python -m src.pipeline`: redoslijed koraka i zaštita zamrznutog skupa."""
from __future__ import annotations

from dataclasses import replace

import pytest

from src import pipeline
from src.config import Config


def test_every_step_has_a_function():
    assert list(pipeline.step_functions()) == pipeline.STEPS


def test_split_runs_before_qc_and_smoothing():
    steps = pipeline.STEPS
    assert steps.index("patches") < steps.index("split") < steps.index("qc") < steps.index("smooth")


def test_frozen_dataset_is_refused_as_output():
    with pytest.raises(ValueError):
        pipeline.check_out(pipeline.FROZEN)


def test_frozen_dataset_is_refused_through_a_relative_path(monkeypatch):
    monkeypatch.chdir(pipeline.ROOT)
    with pytest.raises(ValueError):
        pipeline.check_out("outputs/dataset_v2")


def test_run_refuses_frozen_dataset_before_writing_anything():
    with pytest.raises(ValueError):
        pipeline.run_until("ortho", out=pipeline.FROZEN)


def test_default_output_is_never_the_frozen_dataset():
    assert pipeline.default_out(Config()) != pipeline.FROZEN
    assert pipeline.default_out(replace(Config(), DEBUG_MAX_TILES=120)) != pipeline.FROZEN
