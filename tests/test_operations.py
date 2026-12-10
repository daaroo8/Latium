"""
:copyright: 2025 Jakub Res
:license: MIT
:author: Matej Olexa <olexa.matej@gmail.com>
:author: Jakub Res <iresj@fit.vut.cz>
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.command_handlers.operations import run_second_moment


def test_run_second_moment_uses_configured_sample_count(tmp_path: Path, monkeypatch) -> None:
    calls = {}

    class Handler:
        def __init__(self, cfg):
            self.cfg = cfg
            self._layer = 12
            self.second_moment_dir = str(tmp_path)

    def fake_compute_second_moment(handler, *, N_rounds, N_k):
        calls["handler"] = handler
        calls["N_rounds"] = N_rounds
        calls["N_k"] = N_k
        return torch.eye(1), N_rounds * N_k, "SM_Method.WIKIPEDIA"

    monkeypatch.setattr("src.handlers.rome.ModelHandler", Handler)
    monkeypatch.setattr("src.rome.common.compute_second_moment", fake_compute_second_moment)

    cfg = OmegaConf.create(
        {
            "model": {
                "name": "gpt2-large",
                "second_moment_target_samples": 7,
            }
        }
    )

    assert run_second_moment(cfg) == 0
    assert calls["N_rounds"] == 1
    assert calls["N_k"] == 7
    assert (tmp_path / "gpt2-large_12_SM_Method.WIKIPEDIA_7.pt").is_file()


def test_run_second_moment_transforms_the_model_first_and_saves_apart(tmp_path: Path, monkeypatch) -> None:
    order: list[str] = []

    class Handler:
        def __init__(self, cfg):
            self.cfg = cfg
            self._layer = 8
            self.second_moment_dir = str(tmp_path)

    class Transform:
        requires_second_moments = False

        def apply(self, handler, case):
            order.append("transform")

    def fake_compute_second_moment(handler, *, N_rounds, N_k):
        order.append("compute")
        return torch.eye(1), N_rounds * N_k, "SM_Method.WIKIPEDIA"

    monkeypatch.setattr("src.handlers.rome.ModelHandler", Handler)
    monkeypatch.setattr("src.rome.common.compute_second_moment", fake_compute_second_moment)
    monkeypatch.setattr("src.editing.registry.get_edit_method", lambda identifier: Transform())

    cfg = OmegaConf.create(
        {
            "model": {"name": "gpt2-medium", "second_moment_target_samples": 3},
            "command": {"second_moment": {"transform": "int8-only"}},
        }
    )

    assert run_second_moment(cfg) == 0
    assert order == ["transform", "compute"]
    assert (tmp_path / "int8-only" / "gpt2-medium_8_SM_Method.WIKIPEDIA_3.pt").is_file()
    assert not list(tmp_path.glob("*.pt"))


def test_run_second_moment_rejects_a_transform_that_runs_rome(tmp_path: Path, monkeypatch) -> None:
    class Handler:
        def __init__(self, cfg):
            self.cfg = cfg
            self._layer = 8
            self.second_moment_dir = str(tmp_path)

    monkeypatch.setattr("src.handlers.rome.ModelHandler", Handler)
    cfg = OmegaConf.create(
        {
            "model": {"name": "gpt2-medium", "second_moment_target_samples": 3},
            "command": {"second_moment": {"transform": "rome-int8"}},
        }
    )

    with pytest.raises(ValueError, match="runs ROME"):
        run_second_moment(cfg)
