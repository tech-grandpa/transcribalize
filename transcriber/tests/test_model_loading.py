import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.hf_cache import load_cached_first  # noqa: E402
from app.parakeet_transcriber import (  # noqa: E402
    _generation_limit,
    _run_lstms_in_float32,
)


def test_load_cached_first_uses_the_cache_without_the_hub():
    calls = []

    def load(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return "model"

    assert load_cached_first(load, "org/model", dtype="bf16") == "model"
    assert calls == [("org/model", {"local_files_only": True, "dtype": "bf16"})]


def test_load_cached_first_downloads_on_a_cache_miss():
    calls = []

    def load(model_id, **kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise OSError("not cached")
        return "downloaded"

    assert load_cached_first(load, "org/model", dtype="bf16") == "downloaded"
    assert calls == [{"local_files_only": True, "dtype": "bf16"}, {"dtype": "bf16"}]


def test_load_cached_first_does_not_retry_other_errors():
    calls = []

    def load(model_id, **kwargs):
        calls.append(kwargs)
        raise TypeError("unexpected keyword argument 'dtype'")

    with pytest.raises(TypeError):
        load_cached_first(load, "org/model", dtype="bf16")
    assert len(calls) == 1


def _parakeet_bundle(model):
    torch = SimpleNamespace(tensor=lambda data, device=None: data)
    return SimpleNamespace(torch=torch, model=model)


def test_parakeet_generation_limit_matches_the_encoder_capacity():
    encoder = SimpleNamespace(
        _get_subsampling_output_length=lambda lengths: SimpleNamespace(item=lambda: -(-lengths[0] // 8))
    )
    model = SimpleNamespace(encoder=encoder, max_symbols_per_step=10, device="cuda")
    inputs = {"input_features": SimpleNamespace(shape=(1, 488, 128))}

    assert _generation_limit(_parakeet_bundle(model), inputs) == {"max_new_tokens": 610}


def test_parakeet_generation_limit_falls_back_to_the_model_default():
    model = SimpleNamespace(device="cpu")

    assert _generation_limit(_parakeet_bundle(model), {"input_features": None}) == {}
    assert _generation_limit(_parakeet_bundle(model), {}) == {}


def test_parakeet_lstm_runs_in_float32_and_returns_the_model_dtype():
    torch = pytest.importorskip("torch")

    torch.manual_seed(0)
    model = torch.nn.Sequential()
    model.lstm = torch.nn.LSTM(input_size=8, hidden_size=8, num_layers=2, batch_first=True)
    reference = torch.nn.LSTM(input_size=8, hidden_size=8, num_layers=2, batch_first=True)
    reference.load_state_dict(model.lstm.state_dict())
    model.to(torch.bfloat16)

    _run_lstms_in_float32(torch, model)

    assert all(p.dtype == torch.float32 for p in model.lstm.parameters())
    x = torch.randn(1, 3, 8)
    state = (torch.zeros(2, 1, 8), torch.zeros(2, 1, 8))
    output, (hidden, cell) = model.lstm(x.to(torch.bfloat16), tuple(s.to(torch.bfloat16) for s in state))
    assert output.dtype == hidden.dtype == cell.dtype == torch.bfloat16

    expected, _ = reference(x.to(torch.bfloat16).float(), state)
    assert torch.allclose(output.float(), expected, atol=2e-2)
