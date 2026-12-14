"""Shared scorer interface: tokenization, target-span detection, batching and OOM backoff.

Both backends (MLX and PyTorch) inherit from BaseScorer and only implement _score_batch(), so they
score exactly the same token ids with exactly the same target span.

How the target span is found (the part worth understanding):
  1. We tokenize prefix + target as ONE string with the original Hugging Face tokenizer, because
     tokenizing them separately can give different tokens at the boundary (": " + "Foo" vs ": Foo").
  2. The tokenizer returns character offsets (start, end) for each token. The target starts at
     character len(prefix). A token is a target token if it ends after that point. A token that
     straddles the boundary (e.g. " Foo", whose leading space belongs to the prefix) therefore
     counts as a target token: predicting it is predicting the start of the headline.
  3. Target tokens must form a contiguous run at the end of the sequence; we check this.
The log-prob of target token i comes from the model's output at position i-1, so the target needs
at least one token before it.
"""

from __future__ import annotations

import json

from transformers import AutoTokenizer

from ..utils import PROJECT_ROOT


def pinned_revision(hf_id: str) -> str | None:
    """The Hub commit every backend uses for this model.

    If an MLX checkpoint was converted already, its checkpoint.json fixes the revision, so the
    PyTorch reference and the tokenizer load exactly the same weights and files. Otherwise we take
    the repo's current commit (the MLX conversion would pin the same one). None if offline.
    """
    for meta in sorted((PROJECT_ROOT / "models" / "mlx").glob("*/checkpoint.json")):
        info = json.loads(meta.read_text())
        if info.get("source") == hf_id:
            return info["revision"]
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(hf_id).sha
    except Exception:
        return None


def load_tokenizer(hf_id: str, revision: str | None = None):
    revision = revision or pinned_revision(hf_id)
    tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    if not tok.is_fast:
        raise ValueError(f"{hf_id}: need a fast tokenizer for offset mapping")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


class BaseScorer:
    backend = "base"

    def __init__(self, hf_id: str, batch_size: int | str = "auto", max_auto_batch: int = 16,
                 max_positions: int | None = None):
        self.model_id = hf_id
        self.revision = pinned_revision(hf_id)
        self.tokenizer = load_tokenizer(hf_id, self.revision)
        self.batch_size = max_auto_batch if batch_size == "auto" else int(batch_size)
        self.max_positions = max_positions

    # ---- shared --------------------------------------------------------------------------
    def encode(self, prefix: str, target: str) -> tuple[list[int], int]:
        """Token ids of prefix + target, and how many of the final tokens belong to the target."""
        if not target:
            raise ValueError("empty target")
        enc = self.tokenizer(prefix + target, add_special_tokens=True, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        special = set(self.tokenizer.all_special_ids)
        t_start = len(prefix)
        is_target = [end > t_start and tid not in special for tid, (_, end) in zip(ids, offsets)]
        n_target = sum(is_target)
        if n_target == 0 or not all(is_target[-n_target:]):
            raise ValueError("target tokens are not a contiguous suffix of the sequence")
        if n_target >= len(ids):
            raise ValueError("no prefix token before the target")
        if self.max_positions and len(ids) > self.max_positions:
            raise ValueError(f"sequence of {len(ids)} tokens exceeds model limit {self.max_positions}")
        return ids, n_target

    def score(self, pairs: list[tuple[str, str]], progress: bool = False) -> list[tuple[float, int]]:
        """Summed target log-prob and target token count for each (prefix, target) pair.

        Pairs are sorted by length (longest first) so each batch needs little padding. On
        out-of-memory the batch size is halved and the batch retried; the smaller size is kept.
        """
        encoded = [self.encode(p, t) for p, t in pairs]
        order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i][0]))
        results: list[tuple[float, int] | None] = [None] * len(encoded)
        bar = None
        if progress:
            from tqdm import tqdm
            bar = tqdm(total=len(order), desc=f"{self.backend}:{self.model_id}")
        i = 0
        while i < len(order):
            idx = order[i:i + self.batch_size]
            try:
                out = self._score_batch([encoded[j] for j in idx])
            except Exception as err:
                if not self.is_oom(err) or self.batch_size == 1:
                    raise
                self.free_cache()
                self.batch_size //= 2
                print(f"[{self.backend}] out of memory, batch size -> {self.batch_size}")
                continue
            for j, r in zip(idx, out):
                results[j] = r
            i += len(idx)
            if bar:
                bar.update(len(idx))
        if bar:
            bar.close()
        return results  # type: ignore[return-value]

    def mean_logprobs(self, pairs: list[tuple[str, str]], **kw) -> list[float]:
        """s = summed target log-prob / number of target tokens, for each pair."""
        return [s / n for s, n in self.score(pairs, **kw)]

    @staticmethod
    def is_oom(err: BaseException) -> bool:
        msg = str(err).lower()
        return "out of memory" in msg or "outofmemory" in type(err).__name__.lower() or "malloc" in msg

    # ---- backend-specific ----------------------------------------------------------------
    def _score_batch(self, encoded: list[tuple[list[int], int]]) -> list[tuple[float, int]]:
        raise NotImplementedError

    def free_cache(self) -> None:
        pass

    def describe(self) -> dict:
        """Backend, checkpoint and dtype, for run logs and the triage table."""
        raise NotImplementedError
