"""Reference backend: PyTorch on Apple MPS, falling back to CPU.

Batching uses LEFT padding so that every sequence ends at the same position. Then the target
tokens are always in the last few positions, and we ask the model for logits only there
(`logits_to_keep`), which avoids a [batch, seq_len, vocab] tensor (many GB for Gemma's 262k
vocabulary). Because left padding shifts positions, we pass explicit position_ids so each real
token gets the position it would have unpadded.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM

from .base import BaseScorer


def pick_torch_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class TorchScorer(BaseScorer):
    backend = "torch"

    def __init__(self, hf_id: str, device: str = "auto", dtype: str = "float32",
                 batch_size: int | str = "auto", max_auto_batch: int = 16):
        super().__init__(hf_id, batch_size, max_auto_batch)
        self.device = pick_torch_device(device)
        self.dtype = getattr(torch, dtype)
        # Same Hub commit as the MLX checkpoint (self.revision, see base.pinned_revision).
        self.model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=self.dtype, revision=self.revision
                                                          ).to(self.device).eval()
        self.max_positions = getattr(self.model.config, "max_position_embeddings", None)

    @torch.no_grad()
    def _score_batch(self, encoded):
        pad = self.tokenizer.pad_token_id
        L = max(len(ids) for ids, _ in encoded)
        input_ids = torch.full((len(encoded), L), pad, dtype=torch.long)
        mask = torch.zeros((len(encoded), L), dtype=torch.long)
        for row, (ids, _) in enumerate(encoded):
            input_ids[row, L - len(ids):] = torch.tensor(ids)   # left padding
            mask[row, L - len(ids):] = 1
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        input_ids, mask, position_ids = (t.to(self.device) for t in (input_ids, mask, position_ids))

        n_targets = torch.tensor([n for _, n in encoded], device=self.device)
        K = int(n_targets.max()) + 1                     # last K positions predict every target token
        logits = self.model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                            logits_to_keep=K).logits      # [B, K, V] for positions L-K .. L-1
        logp = logits[:, :-1].float().log_softmax(-1)     # predictions for tokens at L-K+1 .. L-1
        labels = input_ids[:, L - K + 1:]
        token_lp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)   # [B, K-1]
        # Row j's target is its last n_j tokens, i.e. the last n_j columns here.
        cols = torch.arange(K - 1, device=self.device)
        target_mask = cols.unsqueeze(0) >= (K - 1 - n_targets).unsqueeze(1)
        sums = (token_lp * target_mask).sum(-1)
        return [(float(s), int(n)) for s, n in zip(sums.cpu(), n_targets.cpu())]

    def free_cache(self):
        if self.device.type == "mps":
            torch.mps.empty_cache()

    def describe(self):
        rev = (self.revision or "unpinned")[:8]
        return {"backend": f"torch-{self.device.type}", "checkpoint": f"{self.model_id}@{rev} (HF weights)",
                "dtype": str(self.dtype).replace("torch.", "")}
