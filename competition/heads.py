"""Inference head definitions copied from ARGOS train_v5_cluster.py.
Keep checkpoint parameter names and forward equations unchanged.
"""
from __future__ import annotations
import math
import torch as _torch
import torch.nn as _nn
import torch.nn.functional as _F

def build_v5_modules(hidden_size: int, n_writers: int, n_sources: int, n_procs: int):
    import torch
    import torch.nn as nn

    class AttentionMeanPool(nn.Module):
        def __init__(self, h: int):
            super().__init__()
            self.attn = nn.Linear(h, 1)
            self.proj = nn.Sequential(nn.LayerNorm(2 * h), nn.Linear(2 * h, h), nn.GELU())

        def forward(self, h: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
            # h: (B, T, H), pool_mask: (B, T) float/bool over supervised tokens
            m = pool_mask.float()
            denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_h = (h * m.unsqueeze(-1)).sum(dim=1) / denom
            scores = self.attn(h).squeeze(-1).masked_fill(m == 0, -1e9)
            w = torch.softmax(scores, dim=1)
            attn_h = (h * w.unsqueeze(-1)).sum(dim=1)
            return self.proj(torch.cat([mean_h, attn_h], dim=-1))

    pool = AttentionMeanPool(hidden_size)
    head = nn.Linear(hidden_size, 2)
    aux = nn.ModuleDict({
        "ordinal": nn.Linear(hidden_size, 3),        # CORAL cumulative P(edit_level >= 1,2,3)
        "writer": nn.Linear(hidden_size, max(2, n_writers)),
        "source": nn.Linear(hidden_size, max(2, n_sources)),
        "proc": nn.Linear(hidden_size, max(2, n_procs)),
        "humanizer": nn.Linear(hidden_size, 2),      # stop-grad light_edit/antislop probe
    })
    log_vars = nn.Parameter(torch.zeros(5))          # [binary, ordinal, writer, source, proc]
    return pool, head, aux, log_vars


if _nn is not None:
    class MeldV2Head(_nn.Module):
        """MELD v2 multi-anchor token-level contrast head with Top-Quantile Mean (TQM) pooling.

        Projects each supervised token's hidden state into a unit-normalized style space, computes
        per-token AI-vs-closest-human contrast against M learned human register anchors via smooth
        LogSumExp soft-min (so diverse human genres specialize across anchors while all M anchors
        receive non-zero gradients), smoothly bounds token contrasts to [-contrast_clip, +contrast_clip],
        and aggregates the top ceil(tqm_rho * n_valid) valid tokens via Top-Quantile Mean (TQM).

        Returns calibrated 2-class logits [-doc_score/2, +doc_score/2] so:
          - logits[:, 1] - logits[:, 0] == doc_score
          - softmax(logits, dim=-1)[:, 1] == sigmoid(doc_score)
        """

        def __init__(
            self,
            hidden_size: int,
            num_human_anchors: int = 8,
            tqm_rho: float = 0.25,
            contrast_clip: float = 30.0,
            style_dim: int | None = None,
            anchor_temp: float = 4.0,
        ):
            super().__init__()
            if num_human_anchors < 1:
                raise ValueError(f"num_human_anchors must be >= 1, got {num_human_anchors}")
            if not (0.0 < tqm_rho <= 1.0):
                raise ValueError(f"tqm_rho must be in (0, 1], got {tqm_rho}")
            if contrast_clip <= 0.0:
                raise ValueError(f"contrast_clip must be > 0, got {contrast_clip}")
            if anchor_temp <= 0.0:
                raise ValueError(f"anchor_temp must be > 0, got {anchor_temp}")

            self.hidden_size = int(hidden_size)
            self.num_human_anchors = int(num_human_anchors)
            self.tqm_rho = float(tqm_rho)
            self.contrast_clip = float(contrast_clip)
            self.style_dim = int(style_dim) if style_dim is not None else min(256, int(hidden_size))
            self.anchor_temp = float(anchor_temp)

            self.norm = _nn.LayerNorm(self.hidden_size)
            self.proj = _nn.Linear(self.hidden_size, self.style_dim)
            self.human_anchors = _nn.Parameter(_torch.empty(self.num_human_anchors, self.style_dim))
            self.ai_anchor = _nn.Parameter(_torch.empty(self.style_dim))
            self.contrast_scale = _nn.Parameter(_torch.tensor(10.0))
            self.contrast_bias = _nn.Parameter(_torch.tensor(0.0))
            self._reset_anchors()

        def _reset_anchors(self) -> None:
            with _torch.no_grad():
                if self.num_human_anchors <= self.style_dim:
                    _nn.init.orthogonal_(self.human_anchors)
                else:
                    _nn.init.normal_(self.human_anchors, std=1.0)
                self.human_anchors.copy_(_F.normalize(self.human_anchors, p=2, dim=-1, eps=1e-6))
                _nn.init.normal_(self.ai_anchor, std=1.0)
                self.ai_anchor.copy_(_F.normalize(self.ai_anchor, p=2, dim=-1, eps=1e-6))

        def token_contrasts(self, h: _torch.Tensor) -> _torch.Tensor:
            """Compute bounded per-token contrast scores of shape (B, T) in [-contrast_clip, +contrast_clip]."""
            z = _F.normalize(self.proj(self.norm(h)), p=2, dim=-1, eps=1e-6)  # (B, T, D)
            h_anc = _F.normalize(self.human_anchors, p=2, dim=-1, eps=1e-6)   # (M, D)
            a_anc = _F.normalize(self.ai_anchor, p=2, dim=-1, eps=1e-6)       # (D,)

            sim_h = _torch.einsum("btd,md->btm", z, h_anc)                    # (B, T, M)
            sim_a = _torch.einsum("btd,d->bt", z, a_anc)                      # (B, T)

            # Smooth closest human anchor (soft-max similarity == soft-min AI-vs-human contrast)
            tau = self.anchor_temp
            closest_sim_h = (
                _torch.logsumexp(tau * sim_h, dim=-1) - math.log(self.num_human_anchors)
            ) / tau                                                            # (B, T)

            raw_contrast = self.contrast_scale * (sim_a - closest_sim_h) + self.contrast_bias
            c = self.contrast_clip
            return c * _torch.tanh(raw_contrast / c)

        def tqm_pool(self, token_scores: _torch.Tensor, pool_mask: _torch.Tensor) -> _torch.Tensor:
            """Top-Quantile Mean over the top ceil(tqm_rho * n_valid) valid tokens per sequence."""
            _, T = token_scores.shape
            valid = pool_mask > 0
            row_has_valid = valid.any(dim=1)
            if not bool(row_has_valid.all()):
                valid = valid.clone()
                valid[~row_has_valid, 0] = True

            # Finite sentinel strictly below -contrast_clip prevents pad leakage and 0 * (-inf) NaNs.
            sentinel = -(self.contrast_clip + 1e4)
            masked = _torch.where(valid, token_scores, token_scores.new_full((), sentinel))
            sorted_scores, _ = _torch.sort(masked, dim=1, descending=True)

            n_valid = valid.sum(dim=1)
            k = _torch.ceil(n_valid.float() * self.tqm_rho).long().clamp(min=1)
            k = _torch.minimum(k, n_valid)

            positions = _torch.arange(T, device=token_scores.device).unsqueeze(0)
            keep = positions < k.unsqueeze(1)
            top_vals = _torch.where(keep, sorted_scores, _torch.zeros_like(sorted_scores))
            return top_vals.sum(dim=1) / k.to(token_scores.dtype)

        def forward(self, h: _torch.Tensor, pool_mask: _torch.Tensor) -> _torch.Tensor:
            """Return calibrated 2-class logits [-doc_score/2, +doc_score/2] of shape (B, 2)."""
            tok_scores = self.token_contrasts(h)
            doc_score = self.tqm_pool(tok_scores, pool_mask)
            return _torch.stack([-0.5 * doc_score, 0.5 * doc_score], dim=-1)


def build_meld_v2_head(
    hidden_size: int,
    num_human_anchors: int = 8,
    tqm_rho: float = 0.25,
    contrast_clip: float = 30.0,
    style_dim: int | None = None,
):
    if _nn is None:
        raise RuntimeError("PyTorch is required to construct MeldV2Head")
    return MeldV2Head(
        hidden_size=hidden_size,
        num_human_anchors=num_human_anchors,
        tqm_rho=tqm_rho,
        contrast_clip=contrast_clip,
        style_dim=style_dim,
    )


