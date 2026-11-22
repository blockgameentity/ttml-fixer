from __future__ import annotations

import torch

from ttml_fixer.services import model_runtime


def test_auto_places_models_in_system_ram_when_free_vram_is_low(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(model_runtime, "model_device_mode", lambda: "auto")
    monkeypatch.setattr(model_runtime, "model_min_free_vram_mib", lambda: 15 * 1024)
    monkeypatch.setattr(model_runtime.gpu_guard, "free_vram_mib", lambda: 12 * 1024)

    assert model_runtime.resolve_model_device("cuda") == "cpu"


def test_auto_keeps_models_on_cuda_with_enough_free_vram(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(model_runtime, "model_device_mode", lambda: "auto")
    monkeypatch.setattr(model_runtime, "model_min_free_vram_mib", lambda: 15 * 1024)
    monkeypatch.setattr(model_runtime.gpu_guard, "free_vram_mib", lambda: 24 * 1024)

    assert model_runtime.resolve_model_device("cuda") == "cuda"


def test_explicit_cpu_and_cuda_overrides_are_respected(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(model_runtime, "model_min_free_vram_mib", lambda: 15 * 1024)
    monkeypatch.setattr(model_runtime.gpu_guard, "free_vram_mib", lambda: 1)

    monkeypatch.setattr(model_runtime, "model_device_mode", lambda: "cpu")
    assert model_runtime.resolve_model_device("cuda") == "cpu"

    monkeypatch.setattr(model_runtime, "model_device_mode", lambda: "cuda")
    assert model_runtime.resolve_model_device("cuda") == "cuda"


def test_cuda_oom_detection_is_narrow():
    assert model_runtime.is_cuda_oom(RuntimeError("CUDA out of memory"))
    assert not model_runtime.is_cuda_oom(RuntimeError("CPU out of memory"))
    assert not model_runtime.is_cuda_oom(RuntimeError("network failed"))
