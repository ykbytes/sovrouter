"""Real AutoModel-backed 10-head CORAL/CRC SovRouter + optional LLMLingua-2-style token-keep head.

ZERO torch.zeros placeholders. Config-driven `head_len`/`tail_len` (default 128+64 = 192),
FP32-protected safety heads (`severity_risk`, `sensitive_data_risk`, `structured_output_strictness`).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

FP32_PROTECTED_HEADS = ("severity_risk", "sensitive_data_risk", "structured_output_strictness")


class CoralHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, num_classes - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class SovRouterBinaryModel(nn.Module):
    """Focused fast binary+multitask encoder (ONNX/QDQ-friendly) matching manifest head_len/tail_len."""

    def __init__(
        self,
        encoder_name: str = "jhu-clsp/ettin-encoder-32m",
        head_len: int = 128,
        tail_len: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.head_len = head_len
        self.tail_len = tail_len
        cfg = AutoConfig.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name, config=cfg)
        hdim = int(getattr(cfg, "hidden_size", 384))
        self.hidden_size = hdim
        self.drop = nn.Dropout(dropout)
        self.hard_head = nn.Linear(hdim, 1)
        # FP32-protected safety heads kept outside INT8 quantization
        self.sev_head = nn.Linear(hdim, 1)
        self.sens_head = nn.Linear(hdim, 1)
        self.strict_head = nn.Linear(hdim, 4)

    def mean_pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.mean_pool(out.last_hidden_state, attention_mask)
        return self.hard_head(self.drop(pooled)).squeeze(-1)

    def forward_multitask(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.drop(self.mean_pool(out.last_hidden_state, attention_mask))
        # Cast safety heads explicitly to float32 for numerical protection
        p32 = pooled.float()
        return {
            "hard_logit": self.hard_head(pooled).squeeze(-1),
            "severity_risk": self.sev_head(p32).squeeze(-1),
            "sensitive_data_risk": self.sens_head(p32).squeeze(-1),
            "structured_output_strictness": self.strict_head(p32),
        }


class SovRouterModel(nn.Module):
    """Full 10-head CORAL/CRC architecture backed by real Hugging Face `AutoModel`."""

    def __init__(
        self,
        encoder_name: str = "jhu-clsp/ettin-encoder-32m",
        head_len: int = 128,
        tail_len: int = 64,
        struct_dim: int = 32,
        fusion_dim: int = 128,
        enable_token_keep_head: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.window_head = head_len
        self.window_tail = tail_len
        cfg = AutoConfig.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name, config=cfg)
        self.hidden = int(getattr(cfg, "hidden_size", 384))
        self.attn_pool = nn.Linear(self.hidden, 1)
        self.fusion = nn.Sequential(
            nn.Linear(self.hidden + struct_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
        )
        self.tier = CoralHead(fusion_dim, 4)
        self.difficulty = nn.Linear(fusion_dim, 1)
        self.needs_thinking = nn.Linear(fusion_dim, 1)
        self.reasoning_budget = CoralHead(fusion_dim, 4)
        self.itops_domain = nn.Linear(fusion_dim, 10)
        # FP32-protected safety heads
        self.severity = CoralHead(fusion_dim, 4)
        self.sensitive = nn.Linear(fusion_dim, 4)
        self.strictness = nn.Linear(fusion_dim, 4)
        self.context_action = nn.Linear(fusion_dim, 4)
        self.est_tokens = CoralHead(fusion_dim, 4)
        self.abstain = nn.Linear(fusion_dim, 1)
        self.token_keep_head: Optional[nn.Linear] = (
            nn.Linear(self.hidden, 1) if enable_token_keep_head else None
        )
        self.fp32_heads = set(FP32_PROTECTED_HEADS)

    def pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn_pool(h).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e4)
        w = torch.softmax(scores, dim=1)
        return (w.unsqueeze(-1) * h).sum(dim=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        struct_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        enc = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = enc.last_hidden_state
        pooled = self.pool(h, attention_mask)
        fused = self.fusion(torch.cat([pooled, struct_features.to(pooled.dtype)], dim=-1))
        fused32 = fused.float()
        out: Dict[str, torch.Tensor] = {
            "tier_pass_probs": self.tier(fused),
            "difficulty": torch.sigmoid(self.difficulty(fused)),
            "needs_thinking": torch.sigmoid(self.needs_thinking(fused)),
            "reasoning_budget_bucket": self.reasoning_budget(fused),
            "itops_domain": self.itops_domain(fused),
            "severity_risk": self.severity(fused32),
            "sensitive_data_risk": self.sensitive(fused32),
            "structured_output_strictness": self.strictness(fused32),
            "context_action": self.context_action(fused),
            "est_output_tokens": self.est_tokens(fused),
            "abstain": torch.sigmoid(self.abstain(fused)),
        }
        if self.token_keep_head is not None:
            out["token_keep_logits"] = self.token_keep_head(h).squeeze(-1)
        return out


def tokenize_head_tail(tokenizer, text: str, head_len: int = 128, tail_len: int = 64) -> dict:
    """UTF-8 safe head+tail token windowing matching ONNX/Rust manifest."""
    ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
    max_len = head_len + tail_len
    if len(ids) > max_len:
        ids = ids[:head_len] + ids[-tail_len:]
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}
