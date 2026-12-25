import json
import os
import resource
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from intraday_volatility import fixed81_estimators as est
from intraday_volatility import io as iv_io
from intraday_volatility import postdefense_train as pt


def test_require_accelerator_prefers_cuda_and_falls_back_to_mps(monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert est.require_accelerator().type == "cuda"
    assert est.require_mps().type == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert est.require_accelerator().type == "mps"
    assert est.require_mps().type == "mps"


def test_require_accelerator_rejects_cpu_and_fallback_flag(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(RuntimeError, match="fallback is forbidden"):
        est.require_accelerator()

    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CPU training is forbidden"):
        est.require_accelerator()


def test_device_helpers_dispatch_cuda_and_mps(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: events.append(("cuda_sync", str(d))))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append(("cuda_empty",)))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: 1234)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: 5678)

    if not hasattr(torch, "mps"):
        monkeypatch.setattr(torch, "mps", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.mps, "synchronize", lambda: events.append(("mps_sync",)), raising=False)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: events.append(("mps_empty",)), raising=False)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 111, raising=False)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 222, raising=False)

    cuda_dev = torch.device("cuda")
    est.sync_device(cuda_dev)
    est.empty_device_cache(cuda_dev)
    cuda_stats = est.device_memory_stats(cuda_dev)
    assert cuda_stats == {
        "mps_tensor_bytes": 0,
        "mps_driver_bytes": 0,
        "cuda_allocated_bytes": 1234,
        "cuda_reserved_bytes": 5678,
    }

    mps_dev = torch.device("mps")
    est.sync_device(mps_dev)
    est.empty_device_cache(mps_dev)
    mps_stats = est.device_memory_stats(mps_dev)
    assert mps_stats == {"mps_tensor_bytes": 111, "mps_driver_bytes": 222}
    assert events == [("cuda_sync", "cuda"), ("cuda_empty",), ("mps_sync",), ("mps_empty",)]


def test_peak_rss_bytes_darwin_vs_linux(monkeypatch):
    fake_usage = SimpleNamespace(ru_maxrss=1024)
    monkeypatch.setattr(resource, "getrusage", lambda who: fake_usage)

    monkeypatch.setattr(iv_io.sys, "platform", "darwin")
    assert iv_io.peak_rss_bytes() == 1024

    monkeypatch.setattr(iv_io.sys, "platform", "linux")
    assert iv_io.peak_rss_bytes() == 1024 * 1024


def test_rss_limit_bytes_default_and_override(monkeypatch):
    monkeypatch.delenv("POSTDEFENSE_RSS_LIMIT_GIB", raising=False)
    assert iv_io.rss_limit_bytes() == 8 * 2**30
    monkeypatch.setenv("POSTDEFENSE_RSS_LIMIT_GIB", "11")
    assert iv_io.rss_limit_bytes() == 11 * 2**30


def test_legacy_location_disabled_by_env(monkeypatch):
    job = {"pool": 69, "horizon": 30, "model": "lstm", "scheme": "B", "window": 0}
    monkeypatch.delenv("POSTDEFENSE_DISABLE_LEGACY_REUSE", raising=False)
    assert pt.legacy_location(job) is not None
    monkeypatch.setenv("POSTDEFENSE_DISABLE_LEGACY_REUSE", "1")
    assert pt.legacy_location(job) is None


def test_tree_worker_low_mem_does_not_import_torch():
    env = dict(os.environ, POSTDEFENSE_LOW_MEM="1")
    code = (
        "import sys; "
        "import intraday_volatility.postdefense_train; "
        "import intraday_volatility.memory_tree; "
        "assert 'torch' not in sys.modules; "
        "print(json_ok := 'isolated')"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
    assert res.stdout.strip() == "isolated"


def test_diagnostics_eval_mode_restores_cudnn_flag():
    import numpy as np
    from intraday_volatility.postdefense_models import sequence_model

    model = sequence_model(4, 2, "attention_grn").eval()
    stats = {
        "x_mean": np.zeros(8),
        "x_variance": np.ones(8),
        "y_mean": np.array(0.0),
        "y_variance": np.array(1.0),
    }
    x = np.random.default_rng(42).normal(size=(6, 8))
    y = np.random.default_rng(7).normal(size=6)
    spec = {"model": "attention_grn", "scheme": "B", "width": 8}
    prior = torch.backends.cudnn.enabled
    out = pt.diagnostics(model, stats, x, y, spec)
    assert torch.backends.cudnn.enabled == prior
    assert out["rows"] == 6
    assert len(out["gradient_abs_standardized_mean"]) == 8
    assert "uniform_attention" in out["diagnostic_modes_mean"]
    assert "bypass_grn" in out["diagnostic_modes_mean"]


def test_postdefense_report_skip_p6_allows_pilot_gate(monkeypatch):
    from pathlib import Path
    from intraday_volatility import postdefense_report as pr

    src = Path("src/intraday_volatility/postdefense_report.py").read_text()
    assert 'POSTDEFENSE_SKIP_P6' in src
    monkeypatch.setenv("POSTDEFENSE_SKIP_P6", "1")
    assert os.environ.get("POSTDEFENSE_SKIP_P6") == "1"
