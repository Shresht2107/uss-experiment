"""Target-only log-likelihood scorers: MLX (main) and PyTorch-MPS (reference), same interface.

    scorer = make_scorer("Qwen/Qwen3-0.6B-Base", cfg["scoring"])          # backend from config
    scorer.score([(prefix, target), ...])  -> [(sum_logprob, n_target_tokens), ...]
"""

from .base import BaseScorer, load_tokenizer


def make_scorer(hf_id: str, scfg: dict, backend: str | None = None, dtype: str | None = None,
                batch_size=None) -> BaseScorer:
    backend = backend or scfg["backend"]
    bs = batch_size if batch_size is not None else scfg["batch_size"]
    if backend == "mlx":
        from .mlx_scorer import MLXScorer
        return MLXScorer(hf_id, dtype=dtype or scfg["mlx"]["dtype"], batch_size=bs,
                         max_auto_batch=scfg["max_auto_batch"],
                         cache_limit_gb=scfg["mlx"].get("cache_limit_gb"))
    if backend == "torch":
        from .torch_scorer import TorchScorer
        return TorchScorer(hf_id, device=scfg["torch"]["device"], dtype=dtype or scfg["torch"]["dtype"],
                           batch_size=bs, max_auto_batch=scfg["max_auto_batch"])
    raise ValueError(f"unknown backend {backend!r}")


__all__ = ["BaseScorer", "load_tokenizer", "make_scorer"]
