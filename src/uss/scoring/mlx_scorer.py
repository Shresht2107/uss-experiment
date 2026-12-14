"""Main backend: MLX on the Apple GPU, unquantized (fp32 by default; see README, Precision).

Checkpoints: we convert the ORIGINAL Hugging Face repo ourselves with mlx_lm.convert, without
quantization, pinned to the repo's current commit, into models/mlx/<org>__<name>-<dtype>/. A
checkpoint.json next to the weights records source repo, revision and dtype. (Many mlx-community
checkpoints are 4-bit, which would change the scores.)

Forward pass (teacher forcing, our own; mlx_lm.generate only samples):
  * Batches use RIGHT padding. In a causal model a token only attends to earlier tokens, so pad
    tokens placed after a sequence cannot change that sequence's outputs, and positions start at 0
    for every row. No attention mask is needed. (Tests check padded == unpadded.)
  * We run the transformer body (`model.model`) to get hidden states [B, L, D], gather only the
    positions that predict target tokens, and apply the output head there. This avoids building
    [B, L, vocab] logits.
  * Models differ in where the head lives (lm_head, tied embed_tokens, GPT-2's wte). At load time we
    pick the candidate whose output matches the full model forward, and fail loudly if none does.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

from ..utils import PROJECT_ROOT
from .base import BaseScorer

MLX_DIR = PROJECT_ROOT / "models" / "mlx"


def checkpoint_dir(hf_id: str, dtype: str) -> Path:
    return MLX_DIR / f"{hf_id.replace('/', '__')}-{dtype}"


def ensure_checkpoint(hf_id: str, dtype: str = "float32", revision: str | None = None) -> Path:
    """Convert the original HF repo to an unquantized MLX checkpoint once; reuse it afterwards."""
    path = checkpoint_dir(hf_id, dtype)
    if (path / "checkpoint.json").exists():
        return path
    import mlx_lm
    from huggingface_hub import HfApi
    from mlx_lm.convert import convert

    revision = revision or HfApi().model_info(hf_id).sha
    path.parent.mkdir(parents=True, exist_ok=True)
    convert(hf_path=hf_id, mlx_path=str(path), quantize=False, dtype=dtype, revision=revision)
    meta = {"source": hf_id, "revision": revision, "dtype": dtype, "quantized": False,
            "converted_with": f"mlx_lm {mlx_lm.__version__}"}
    (path / "checkpoint.json").write_text(json.dumps(meta, indent=2))
    return path


class MLXScorer(BaseScorer):
    backend = "mlx"

    def __init__(self, hf_id: str, dtype: str = "float32", batch_size: int | str = "auto",
                 max_auto_batch: int = 16, cache_limit_gb: float | None = 2.0):
        from mlx_lm import load

        super().__init__(hf_id, batch_size, max_auto_batch)
        self.dtype = dtype
        # Bound MLX's buffer cache (freed buffers kept for reuse). Unbounded, it fills RAM when
        # batch shapes vary. This is process-wide in MLX, not per scorer.
        self.cache_limit_gb = cache_limit_gb
        if cache_limit_gb is not None:
            mx.set_cache_limit(int(cache_limit_gb * 1e9))
        self.path = ensure_checkpoint(hf_id, dtype, self.revision)
        self.checkpoint = json.loads((self.path / "checkpoint.json").read_text())
        if self.revision and self.checkpoint["revision"] != self.revision:
            raise RuntimeError(f"{hf_id}: checkpoint {self.path.name} is at {self.checkpoint['revision']}, "
                               f"but other checkpoints of this model pin {self.revision}")
        self.model, _ = load(str(self.path))   # tokenizer: the shared HF one from BaseScorer
        cfg = json.loads((self.path / "config.json").read_text())
        self.max_positions = cfg.get("max_position_embeddings") or cfg.get("n_positions")
        self.head = self._find_head()

    def _find_head(self):
        """Pick the output head whose result equals the full forward pass on a probe input."""
        m = self.model
        candidates = []
        if hasattr(m, "lm_head"):
            candidates.append(("lm_head", m.lm_head))
        for name in ("embed_tokens", "wte"):
            emb = getattr(m.model, name, None)
            if emb is not None:
                candidates.append((f"{name}.as_linear", emb.as_linear))
        probe = mx.array([self.tokenizer("A short probe sentence for the head check.")["input_ids"]])
        full = m(probe).astype(mx.float32)
        hidden = m.model(probe)
        for name, fn in candidates:
            if fn(hidden).shape == full.shape and mx.allclose(fn(hidden).astype(mx.float32), full, atol=1e-3).item():
                self.head_name = name
                return fn
        raise RuntimeError(f"{self.model_id}: no output head reproduces the model's logits "
                           f"(tried {[c[0] for c in candidates]})")

    def _score_batch(self, encoded):
        B = len(encoded)
        L = max(len(ids) for ids, _ in encoded)
        T = max(n for _, n in encoded)
        pad = self.tokenizer.pad_token_id
        ids_np = [ids + [pad] * (L - len(ids)) for ids, _ in encoded]           # right padding
        # For row j (length n_j, t_j target tokens), target tokens sit at n_j - t_j .. n_j - 1 and
        # are predicted by hidden states at n_j - t_j - 1 .. n_j - 2. Rows with fewer than T target
        # tokens repeat their last valid index; those extra columns are masked out below.
        pred_pos, label_pos, valid = [], [], []
        for ids, t in encoded:
            n = len(ids)
            pp = [n - t - 1 + min(k, t - 1) for k in range(T)]
            pred_pos.append(pp)
            label_pos.append([p + 1 for p in pp])
            valid.append([k < t for k in range(T)])
        x = mx.array(ids_np)
        pred_pos, label_pos, valid = mx.array(pred_pos), mx.array(label_pos), mx.array(valid)

        hidden = self.model.model(x)                                             # [B, L, D]
        h = mx.take_along_axis(hidden, pred_pos[..., None], axis=1)              # [B, T, D]
        logits = self.head(h).astype(mx.float32)                                 # [B, T, V]
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        labels = mx.take_along_axis(x, label_pos, axis=1)                        # [B, T]
        token_lp = mx.take_along_axis(logp, labels[..., None], axis=-1).squeeze(-1)
        sums = mx.sum(mx.where(valid, token_lp, 0.0), axis=-1)
        mx.eval(sums)
        return [(float(s), int(t)) for s, (_, t) in zip(sums.tolist(), encoded)]

    def free_cache(self):
        mx.clear_cache()

    def describe(self):
        c = self.checkpoint
        import os
        return {"backend": "mlx", "checkpoint": f"{c['source']}@{c['revision'][:8]} → MLX {c['dtype']} (unquantized)",
                "dtype": self.dtype, "head": self.head_name, "mlx_tf32": os.environ.get("MLX_ENABLE_TF32"),
                "cache_limit_gb": self.cache_limit_gb}
