import pytest

from uss.utils import load_config


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: loads a real model (Qwen3-0.6B-Base)")


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def tiny_scorer(cfg):
    """PyTorch backend on CPU, fp32 (used by prompt tests that only need the tokenizer)."""
    from uss.scoring.torch_scorer import TorchScorer
    return TorchScorer(cfg["models"]["test_model"], device="cpu", dtype="float32", batch_size=4)


@pytest.fixture(scope="session")
def tiny_qwen_torch(cfg):
    from uss.scoring.torch_scorer import TorchScorer
    return TorchScorer(cfg["models"]["test_model_backends"], device="cpu", dtype="float32", batch_size=4)


@pytest.fixture(scope="session")
def tiny_mlx(cfg):
    from uss.scoring.mlx_scorer import MLXScorer
    return MLXScorer(cfg["models"]["test_model_backends"], dtype="float32", batch_size=4)


@pytest.fixture(params=["torch", "mlx"])
def tiny_any(request, tiny_qwen_torch, tiny_mlx):
    """Same tiny Qwen3 checkpoint, fp32, on each backend."""
    return {"torch": tiny_qwen_torch, "mlx": tiny_mlx}[request.param]
