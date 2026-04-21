"""Unit tests for TPU device abstraction helpers in state.emb.utils."""

import importlib.util
import sys
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
import torch


def _load_utils():
    """Load state.emb.utils directly, bypassing the package __init__ to avoid heavy deps."""
    spec = importlib.util.spec_from_file_location(
        "state_emb_utils",
        "/tmp/state-tpu/src/state/emb/utils.py",
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


utils = _load_utils()
get_device = utils.get_device
get_device_type = utils.get_device_type
get_precision_config = utils.get_precision_config
autocast_ctx = utils.autocast_ctx


# ---------------------------------------------------------------------------
# get_device
# ---------------------------------------------------------------------------

def test_get_device_cpu():
    device = get_device("cpu")
    assert str(device) == "cpu"


def test_get_device_cuda_explicit():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = get_device("cuda")
    assert str(device) == "cuda"


def test_get_device_auto_returns_cpu_when_no_cuda_no_xla(monkeypatch):
    """auto with no CUDA and no torch_xla installed → CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with patch.dict(sys.modules, {"torch_xla": None, "torch_xla.core": None, "torch_xla.core.xla_model": None}):
        device = get_device("auto")
    assert str(device) == "cpu"


def _make_xla_modules(fake_device):
    """Build a consistent set of sys.modules mocks for torch_xla."""
    xm_mock = MagicMock()
    xm_mock.xla_device.return_value = fake_device
    core_mock = MagicMock()
    core_mock.xla_model = xm_mock
    root_mock = MagicMock()
    root_mock.core = core_mock
    return root_mock, core_mock, xm_mock


def test_get_device_tpu_mocked():
    """get_device('tpu') calls xm.xla_device()."""
    fake_device = torch.device("cpu")
    root_mock, core_mock, xm_mock = _make_xla_modules(fake_device)
    with patch.dict(sys.modules, {"torch_xla": root_mock, "torch_xla.core": core_mock, "torch_xla.core.xla_model": xm_mock}):
        device = get_device("tpu")
    assert device == fake_device
    xm_mock.xla_device.assert_called_once()


def test_get_device_auto_uses_xla_when_no_cuda(monkeypatch):
    """auto with no CUDA but torch_xla available → calls xm.xla_device()."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fake_device = torch.device("cpu")
    root_mock, core_mock, xm_mock = _make_xla_modules(fake_device)
    with patch.dict(sys.modules, {"torch_xla": root_mock, "torch_xla.core": core_mock, "torch_xla.core.xla_model": xm_mock}):
        device = get_device("auto")
    assert device == fake_device


# ---------------------------------------------------------------------------
# get_device_type
# ---------------------------------------------------------------------------

def test_get_device_type_cpu():
    assert get_device_type(torch.device("cpu")) == "cpu"


def test_get_device_type_cuda():
    assert get_device_type(torch.device("cuda")) == "cuda"
    assert get_device_type(torch.device("cuda:0")) == "cuda"


def test_get_device_type_xla():
    fake = MagicMock()
    fake.__str__ = lambda self: "xla:0"
    assert get_device_type(fake) == "xla"


# ---------------------------------------------------------------------------
# get_precision_config
# ---------------------------------------------------------------------------

def test_precision_cuda():
    assert get_precision_config("cuda") == torch.bfloat16


def test_precision_xla():
    assert get_precision_config("xla") == torch.bfloat16


def test_precision_cpu():
    assert get_precision_config("cpu") == torch.float32


# ---------------------------------------------------------------------------
# autocast_ctx
# ---------------------------------------------------------------------------

def test_autocast_ctx_xla_returns_nullcontext():
    ctx = autocast_ctx("xla", torch.bfloat16)
    assert isinstance(ctx, type(nullcontext()))


def test_autocast_ctx_cpu_returns_autocast():
    ctx = autocast_ctx("cpu", torch.float32)
    assert isinstance(ctx, torch.amp.autocast)


def test_autocast_ctx_cuda_returns_autocast():
    ctx = autocast_ctx("cuda", torch.bfloat16)
    assert isinstance(ctx, torch.amp.autocast)
