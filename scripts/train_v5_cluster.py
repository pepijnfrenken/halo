#!/usr/bin/env python3
"""ARGOS v5 cluster trainer (Qwen3-4B / 8B / 30B-A3B, MELD multi-task + attention pooling).

Addresses every verified v4 bottleneck:
  1. Pools across ALL copy-2 tokens (learned attention + mean pool) instead of only h[:, last].
  2. MELD-style auxiliary heads (ordinal edit-level, writer_family, source, procedure, plus
     stop-gradient humanizer probe) balanced by learned homoscedastic uncertainty weights.
     All auxiliary heads cost zero FLOPs at binary/ordinal serving time.
  3. Pair-aware optimizer steps + paired margin ranking + LogSumExp Top-Push partial-AUC tail
     loss (--loss-mode rank_toppush) to eliminate binary CE saturation and threshold collapse.
  4. Optional attack augmentation (--attack-aug-prob) plus a clean/attacked consistency KL
     (--consistency-kl). --ema-decay averages parameters only and is not a consistency mechanism.
  5. Optional bidirectional causal-unmasking A/B (--attn-mode bidirectional vs repeat2).
  6. Optional MELD v2 multi-anchor head (--head-mode meld_v2): M=8 learned human register anchors,
     bounded [-30, +30] per-token contrasts, Top-Quantile Mean (TQM, rho=0.25) pooling over copy-2
     tokens, decoupled from AttentionMeanPool auxiliary heads (ordinal, writer, source, proc, humanizer),
     with format/attack consistency KL + Huber margin consistency (--consistency-kl).
  7. Multi-GPU DDP via torchrun: broadcasts rank-0 initial weights and all-reduces gradients across
     LoRA, pool, head/meld_head, aux, and log_vars before clipping and stepping. Filters
     passed_gate=False, uses true pad_token_id, logs the val human groups, saves adapters.pt before
     eval, and uses metrics.py strict-`>`.

Usage:
  python scripts/train_v5_cluster.py --pairs data/pairs_v5.jsonl --run v5-s17 --seed 17
  torchrun --standalone --nproc_per_node=2 scripts/train_v5_cluster.py --pairs data/pairs_v5.jsonl --run v5-8b-s17 --base Qwen/Qwen3-8B-Base
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

os.environ.setdefault("USE_HUB_KERNELS", "NO")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v5_corpus import writer_family as _writer_family  # noqa: E402

try:
    import torch as _torch
    import torch.nn as _nn
    import torch.nn.functional as _F
except ImportError:  # pragma: no cover - allow torch-free utility imports
    _torch = None
    _nn = None
    _F = None


def human_group(h: str, pid: str) -> str:
    """Group key for the human document behind a pair.

    The train/val split must never put one human document on both sides. Pair ids are
    `{human}-{family}-{procedure}` after concat, so the same human mirrored by two writers yields two
    pair ids; splitting on the pair id would send them to different sides and the val set would
    contain a human whose text the model had already trained on.
    """
    if h:
        return hashlib.sha1(" ".join(h.split()).encode("utf-8", "replace")).hexdigest()
    return str(pid).rsplit("-", 2)[0]


def jsonl(path: str, limit: int = 0) -> list[dict]:
    out = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if limit and len(out) >= limit:
                break
    return out


def load_v5_pairs(path: str, limit: int = 0) -> tuple[list[dict], int]:
    """Load pairs preserving provenance, writer family, procedure, and edit level."""
    ex = []
    skipped = 0
    for r in jsonl(path, limit):
        if r.get("passed_gate") is False:
            skipped += 1
            continue
        h, m = r.get("human_text"), r.get("mirror_text")
        if not h or not m:
            continue
        meta = r.get("meta") or {}
        src = r.get("source") or meta.get("source", "unknown")
        proc = r.get("procedure") or meta.get("procedure", "brief_expand")
        wf = r.get("writer_family") or meta.get("writer_family") or _writer_family(
            str(r.get("write_model") or meta.get("write_model") or "unknown")
        )
        edit_lvl = int(r.get("edit_level", 3))
        is_hn = bool(r.get("is_hard_neg", False))
        pid = str(r["id"])
        grp = human_group(h, pid)
        ex.append({
            "id": f"{pid}:h", "text": h, "label": 0, "pair": pid, "group": grp,
            "source": src, "writer_family": "__human__", "procedure": "human",
            "edit_level": 0, "is_hard_neg": is_hn,
        })
        ex.append({
            "id": f"{pid}:m", "text": m, "label": 1, "pair": pid, "group": grp,
            "source": src, "writer_family": wf, "procedure": proc,
            "edit_level": max(1, min(3, edit_lvl)), "is_hard_neg": is_hn,
        })
    return ex, skipped


def perturb_attack(text: str, rng: random.Random) -> str:
    """Lightweight RAID-style character/whitespace perturbation for robustness training."""
    kind = rng.choice(("zw", "ws", "case", "punct"))
    words = text.split(" ")
    if len(words) < 6:
        return text
    if kind == "zw":
        out = []
        for w in words:
            if len(w) > 3 and rng.random() < 0.25:
                i = rng.randrange(1, len(w))
                out.append(w[:i] + "\u200b" + w[i:])
            else:
                out.append(w)
        return " ".join(out)
    if kind == "ws":
        return "  ".join(words) if rng.random() < 0.5 else text.replace(", ", " , ")
    if kind == "case":
        return " ".join(w.capitalize() if rng.random() < 0.15 else w for w in words)
    return text.replace("'", "\u2019").replace("-", "\u2014")


def metrics(labels, scores) -> dict:
    import numpy as np
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(labels, dtype=float), np.asarray(scores, dtype=float)
    out: dict = {"n": int(len(y))}
    if len(set(y.tolist())) < 2:
        out.update(auroc=None, note="single class; AUROC undefined, rate reported instead")
        out["rate_ge_0.5"] = float((s >= 0.5).mean())
        return out
    out["auroc"] = float(roc_auc_score(y, s))
    human = np.sort(s[y == 0])
    ai = s[y == 1]
    n_h = len(human)
    for fpr, name in ((0.01, "tpr@1%"), (0.001, "tpr@0.1%")):
        if n_h:
            k_fp = min(int(math.floor(fpr * n_h)), n_h - 1)
            bar = float(human[n_h - 1 - k_fp])
            out[name] = float((ai > bar).mean()) if len(ai) else None
            out[name + "_bar"] = bar
            out[name + "_realised_fpr"] = float((human > bar).mean())
        else:
            out[name] = None
            out[name + "_bar"] = float("nan")
            out[name + "_realised_fpr"] = float("nan")
    out["rate_ge_0.5"] = float((s >= 0.5).mean())
    out["human_q50"] = float(np.median(human)) if n_h else float("nan")
    out["human_q99"] = float(human[max(0, n_h - 1 - int(math.floor(0.01 * n_h)))]) if n_h else float("nan")
    out["ai_q50"] = float(np.median(ai)) if len(ai) else None
    return out


ATTN_LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP_LORA_MODULES = ["gate_proj", "up_proj", "down_proj"]


def build_aux_vocabs(
    examples: list[dict],
    hn_examples: list[dict] | None = None,
) -> tuple[list[str], list[str], list[str], dict[str, int], dict[str, int], dict[str, int]]:
    """Build sorted writer, source, and procedure vocabularies across pairs and paired_hn."""
    combined = list(examples) + (list(hn_examples) if hn_examples else [])
    writers = sorted({e["writer_family"] for e in combined if e.get("label") == 1}) or ["mistral"]
    sources = sorted({e["source"] for e in combined}) or ["unknown"]
    procs = sorted({e["procedure"] for e in combined}) or ["human", "brief_expand"]
    w2i = {w: i for i, w in enumerate(writers)}
    s2i = {s: i for i, s in enumerate(sources)}
    p2i = {p: i for i, p in enumerate(procs)}
    return writers, sources, procs, w2i, s2i, p2i


def is_moe_config(config) -> bool:
    """Return True when a HuggingFace model config declares MoE expert counts."""
    if config is None:
        return False
    for attr in ("num_experts", "num_local_experts"):
        val = getattr(config, attr, None)
        if val is not None and not isinstance(val, bool) and int(val) > 0:
            return True
    return False


def select_lora_target_modules(
    config=None,
    freeze_router: bool = False,
    include_experts: bool = False,
) -> list[str]:
    """Select LoRA target modules; restrict MoE / --freeze-router runs to attention projections."""
    if (freeze_router or is_moe_config(config)) and not include_experts:
        return list(ATTN_LORA_MODULES)
    return list(ATTN_LORA_MODULES) + list(MLP_LORA_MODULES)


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


def _iter_unique_params(modules_and_params, *, require_grad: bool = False):
    """Yield unique parameters/tensors from modules, parameters, or nested iterables."""
    import torch
    seen: set[int] = set()

    def _walk(item):
        if item is None:
            return
        if isinstance(item, torch.nn.Module):
            for p in item.parameters():
                pid = id(p)
                if pid not in seen and (not require_grad or p.requires_grad):
                    seen.add(pid)
                    yield p
        elif isinstance(item, torch.Tensor):
            pid = id(item)
            if pid not in seen and (not require_grad or item.requires_grad):
                seen.add(pid)
                yield item
        else:
            for sub in item:
                yield from _walk(sub)

    yield from _walk(modules_and_params)


def broadcast_ddp_params(modules_and_params, src: int = 0, dist_mod=None) -> int:
    """Broadcast rank-`src` initial weights (and module buffers) so every DDP rank starts identically."""
    import torch
    if dist_mod is None:
        import torch.distributed as dist_mod
        if not (dist_mod.is_available() and dist_mod.is_initialized()):
            return 0

    seen: set[int] = set()
    count = 0

    def _walk_tensors(item):
        if item is None:
            return
        if isinstance(item, torch.nn.Module):
            for p in item.parameters():
                yield p
            for b in item.buffers():
                yield b
        elif isinstance(item, torch.Tensor):
            yield item
        else:
            for sub in item:
                yield from _walk_tensors(sub)

    with torch.no_grad():
        for t in _walk_tensors(modules_and_params):
            tid = id(t)
            if tid in seen:
                continue
            seen.add(tid)
            dist_mod.broadcast(t.data, src=src)
            count += 1
    return count


def sync_ddp_grads(modules_and_params, world_size: int, dist_mod=None) -> int:
    """All-reduce and average gradients across DDP ranks for all trainable parameters.

    Zero-initializes missing gradients (`p.grad is None`) prior to `all_reduce` so ranks cannot
    deadlock when an optional/conditional loss (e.g. AI-only writer head) skips a rank.
    """
    import torch
    if world_size <= 1:
        return 0
    if dist_mod is None:
        import torch.distributed as dist_mod
        if not (dist_mod.is_available() and dist_mod.is_initialized()):
            return 0

    count = 0
    with torch.no_grad():
        for p in _iter_unique_params(modules_and_params, require_grad=True):
            if p.grad is None:
                p.grad = torch.zeros_like(p.data)
            dist_mod.all_reduce(p.grad, op=dist_mod.ReduceOp.SUM)
            p.grad.div_(float(world_size))
            count += 1
    return count


def build_checkpoint_blob(
    *,
    lora_state: dict,
    pool,
    head,
    aux,
    log_vars,
    v5_cfg: dict,
    seed: int,
    base: str,
    meld_head=None,
) -> dict:
    """Assemble the serializable `adapters.pt` checkpoint dictionary for standard or meld_v2 runs."""
    blob = {
        "lora": {k: v.detach().cpu() for k, v in lora_state.items() if "lora_" in k},
        "pool": {k: v.detach().cpu() for k, v in pool.state_dict().items()},
        "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "aux": {k: v.detach().cpu() for k, v in aux.state_dict().items()},
        "log_vars": log_vars.detach().cpu(),
        "v5_config": dict(v5_cfg),
        "seed": seed,
        "base": base,
    }
    if meld_head is not None:
        blob["meld_head"] = {k: v.detach().cpu() for k, v in meld_head.state_dict().items()}
    return blob


def compute_rank_toppush_loss(logits, labels, pair_ids, margin=2.0, tau=5.0):
    import torch
    import torch.nn.functional as F
    z = logits[:, 1] - logits[:, 0]
    # Paired margin ranking within step
    by_p = defaultdict(dict)
    for idx, (pid, lab) in enumerate(zip(pair_ids, labels.tolist())):
        by_p[pid][int(lab)] = idx
    pair_losses = []
    for pid, idx_map in by_p.items():
        if 0 in idx_map and 1 in idx_map:
            diff = z[idx_map[1]] - z[idx_map[0]]
            pair_losses.append(F.softplus(-(diff - margin)))
    l_pair = torch.stack(pair_losses).mean() if pair_losses else z.new_tensor(0.0)

    # Top-Push partial-AUC tail surrogate
    zh = z[labels == 0]
    za = z[labels == 1]
    if len(zh) > 0 and len(za) > 0:
        zh_top = torch.logsumexp(tau * zh, dim=0) / tau
        l_pauc = F.softplus(-(za - zh_top - 1.0)).mean()
    else:
        l_pauc = z.new_tensor(0.0)
    return l_pair, l_pauc


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--paired-hn", default="", help="optional paired hard-negative JSONL (human+mirror)")
    ap.add_argument("--hn-repeat", type=int, default=2)
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--half", type=int, default=1024)
    ap.add_argument("--attn-mode", choices=["repeat2", "bidirectional"], default="repeat2")
    ap.add_argument("--loss-mode", choices=["rank_toppush", "ce"], default="rank_toppush")
    ap.add_argument("--head-mode", choices=["standard", "meld_v2"], default="standard",
                    help="primary detection head: standard (AttentionMeanPool -> Linear) or meld_v2 "
                         "(M human anchors + bounded token contrasts + TQM pooling)")
    ap.add_argument("--num-human-anchors", type=int, default=8,
                    help="number of learned human register anchors when --head-mode meld_v2 (default: 8)")
    ap.add_argument("--tqm-rho", type=float, default=0.25,
                    help="Top-Quantile Mean fraction over valid copy-2 tokens when --head-mode meld_v2")
    ap.add_argument("--contrast-clip", type=float, default=30.0,
                    help="symmetric bound [-clip, +clip] on per-token contrasts when --head-mode meld_v2")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--freeze-router", action="store_true", help="freeze MoE gate/router weights (30B-A3B)")
    ap.add_argument(
        "--lora-include-experts",
        action="store_true",
        help="include routed-expert/MLP projections (gate_proj, up_proj, down_proj) in LoRA targets even on MoE models",
    )
    ap.add_argument("--attack-aug-prob", type=float, default=0.15)
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="parameter-EMA decay for the head/pool weights (e.g. 0.995). This is a weight "
                         "average, NOT a clean/attacked consistency mechanism; use --consistency-kl for that")
    ap.add_argument("--consistency-kl", type=float, default=0.0,
                    help="weight on clean/attacked consistency KL (plus Huber margin consistency in meld_v2) "
                         "over the classification head (0 = off). Adds one extra forward per touched micro-batch")
    ap.add_argument("--consistency-prob", type=float, default=0.5,
                    help="fraction of micro-batches that get an attacked twin when --consistency-kl > 0")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--evals", default="eval_raid_v4,hardpool2_eval_canon2,human_v2_canon")
    return ap


def main() -> int:
    a = build_arg_parser().parse_args()

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    rank = int(os.environ.get("RANK", str(local_rank if local_rank >= 0 else 0)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world_size > 1 and local_rank >= 0
    if ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        dev = f"cuda:{local_rank}"
        is_main = rank == 0
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        is_main = True

    if dev == "cpu":
        print("FATAL: no CUDA device visible", flush=True)
        return 2

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    aug_rng = random.Random(a.seed + 1000 * max(0, rank))
    maxlen = 2 * a.half if a.attn_mode == "repeat2" else 2 * a.half

    ex, skipped = load_v5_pairs(a.pairs, a.limit)
    if skipped and is_main:
        print(f"skipped {skipped} pairs with passed_gate=False", flush=True)

    # Split strictly by HUMAN DOCUMENT, before appending/repeating hard negatives. Splitting on pair id
    # put the same human's text on both sides whenever two writers mirrored it, because concat gives
    # each mirror its own id.
    by_group = defaultdict(list)
    for e in ex:
        by_group[e["group"]].append(e)
    group_ids = sorted(by_group)
    rng.shuffle(group_ids)
    n_val_groups = max(1, int(0.1 * len(group_ids)))
    val_groups = set(group_ids[:n_val_groups])
    train_pairs = [by_group[g] for g in group_ids[n_val_groups:]]
    val = [e for g in sorted(val_groups) for e in by_group[g]]

    hn_ex: list[dict] = []
    if a.paired_hn:
        hn_ex, _ = load_v5_pairs(a.paired_hn)
        hn_by_pair = defaultdict(list)
        for e in hn_ex:
            if e["group"] not in val_groups:
                hn_by_pair[e["pair"]].append(e)
        for _ in range(max(1, a.hn_repeat)):
            for pid, rows in hn_by_pair.items():
                train_pairs.append(rows)
        if is_main:
            print(f"added {len(hn_by_pair)} paired hard negatives x{a.hn_repeat}", flush=True)

    writers, sources, procs, w2i, s2i, p2i = build_aux_vocabs(ex, hn_ex)

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16).to(dev)
    target_modules = select_lora_target_modules(
        model.config,
        freeze_router=a.freeze_router,
        include_experts=a.lora_include_experts,
    )
    if is_main:
        print(f"LoRA target_modules: {target_modules}", flush=True)
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules))
    if a.freeze_router:
        for name, param in model.named_parameters():
            if "router" in name or name.endswith(".gate.weight"):
                param.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    body = model.base_model.model.model
    hidden_size = model.config.hidden_size

    pool, head, aux, log_vars = build_v5_modules(hidden_size, len(writers), len(sources), len(procs))
    pool = pool.to(dev).float()
    head = head.to(dev).float()
    aux = aux.to(dev).float()
    log_vars = torch.nn.Parameter(log_vars.detach().to(dev).float())
    meld_head = None
    if a.head_mode == "meld_v2":
        meld_head = build_meld_v2_head(
            hidden_size,
            num_human_anchors=a.num_human_anchors,
            tqm_rho=a.tqm_rho,
            contrast_clip=a.contrast_clip,
        ).to(dev).float()
        if is_main:
            print(
                f"MELD v2 head enabled: anchors={a.num_human_anchors} "
                f"tqm_rho={a.tqm_rho} contrast_clip={a.contrast_clip} style_dim={meld_head.style_dim}",
                flush=True,
            )

    lora_params = [p for p in model.parameters() if p.requires_grad]
    primary_head = meld_head if meld_head is not None else head
    ddp_modules = [lora_params, pool, primary_head, aux, log_vars]
    if ddp:
        n_bcast = broadcast_ddp_params(ddp_modules, src=0)
        if is_main:
            print(f"DDP world_size={world_size}: broadcast {n_bcast} initial parameter tensors from rank 0", flush=True)

    trainable = (
        lora_params
        + list(pool.parameters())
        + (list(meld_head.parameters()) if meld_head is not None else list(head.parameters()))
        + list(aux.parameters())
        + [log_vars]
    )
    if meld_head is not None:
        primary_w0 = meld_head.proj.weight.detach().clone()
        anchors_w0 = meld_head.human_anchors.detach().clone()
    else:
        primary_w0 = head.weight.detach().clone()
        anchors_w0 = None
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)

    # Flatten pair groups keeping (human, mirror) adjacent for pair-aware steps.
    # Under DDP, shard by pair group (never individual rows, which would put humans on rank 0
    # and AI mirrors on rank 1) and align lengths so every rank executes identical step counts.
    def build_epoch_examples():
        grp = list(train_pairs)
        rng.shuffle(grp)
        if ddp:
            n_per_rank = len(grp) // world_size
            sharded = [
                [e for pair_rows in grp[r:n_per_rank * world_size:world_size] for e in pair_rows]
                for r in range(world_size)
            ]
            min_len = min((len(s) for s in sharded), default=0)
            return sharded[rank][:min_len]
        return [e for pair_rows in grp for e in pair_rows]

    per_rank_ex = len(build_epoch_examples())
    span = max(2, a.bs * a.grad_accum)
    steps_per_ep = max(1, per_rank_ex // span)
    total_steps = min(a.max_steps, steps_per_ep * a.epochs) if a.max_steps else steps_per_ep * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, total_steps))

    ema_head = copy.deepcopy(primary_head).eval() if a.ema_decay > 0 else None
    ema_pool = copy.deepcopy(pool).eval() if a.ema_decay > 0 else None

    def encode_doc(text: str, start_tok: int = 0, limit_tok: int | None = None):
        ids_all = tok(text, add_special_tokens=False)["input_ids"]
        if limit_tok is not None:
            ids = ids_all[start_tok:start_tok + limit_tok]
        elif a.attn_mode == "repeat2":
            ids = ids_all[:a.half]
        else:
            ids = ids_all[:maxlen]
        if a.attn_mode == "repeat2":
            seq = (ids + ids)[:maxlen]
            return seq, len(ids), len(ids_all)
        return ids, len(ids), len(ids_all)

    def forward_batch(enc_items):
        width = max(1, max(len(e[0]) for e in enc_items))
        B = len(enc_items)
        ids = torch.full((B, width), pad_id, dtype=torch.long, device=dev)
        pad_mask = torch.zeros((B, width), dtype=torch.long, device=dev)
        pool_mask = torch.zeros((B, width), dtype=torch.float32, device=dev)
        for k, (seq, half, _) in enumerate(enc_items):
            L = len(seq)
            if L == 0:
                pad_mask[k, 0] = 1
                pool_mask[k, 0] = 1.0
                continue
            ids[k, :L] = torch.tensor(seq, device=dev)
            pad_mask[k, :L] = 1
            if a.attn_mode == "repeat2":
                # Supervise & pool over ALL copy-2 tokens [half : L]
                c2_start = min(half, L - 1)
                pool_mask[k, c2_start:L] = 1.0
            else:
                pool_mask[k, :L] = 1.0

        if a.attn_mode == "bidirectional":
            # 4D bidirectional mask (0 = attend, -inf = mask pad)
            attn_4d = torch.zeros((B, 1, width, width), dtype=torch.bfloat16, device=dev)
            attn_4d = attn_4d.masked_fill(pad_mask[:, None, None, :] == 0, -1e4)
            h = body(input_ids=ids, attention_mask=attn_4d).last_hidden_state
        else:
            h = body(input_ids=ids, attention_mask=pad_mask).last_hidden_state
        h_fp32 = h.float()
        feat = pool(h_fp32, pool_mask)
        logits = meld_head(h_fp32, pool_mask) if meld_head is not None else head(feat)
        return feat, logits

    out_dir = os.path.join(a.out_root, a.run)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    step, losses = 0, []
    stop = False

    model.train(); pool.train(); head.train(); aux.train()
    if meld_head is not None:
        meld_head.train()
    for ep in range(a.epochs):
        flat = build_epoch_examples()
        for i in range(0, len(flat) - span + 1, span):
            opt.zero_grad(set_to_none=True)
            micro_chunks = [flat[j:j + a.bs] for j in range(i, i + span, a.bs)]
            step_loss_val = 0.0
            for chunk in micro_chunks:
                enc = []
                for e in chunk:
                    txt = e["text"]
                    if a.attack_aug_prob > 0 and aug_rng.random() < a.attack_aug_prob:
                        txt = perturb_attack(txt, aug_rng)
                    enc.append(encode_doc(txt))
                feat, logits = forward_batch(enc)
                y = torch.tensor([e["label"] for e in chunk], dtype=torch.long, device=dev)

                # Primary binary CE
                l_bin = F.cross_entropy(logits, y)

                # Clean/attacked consistency KL. --ema-decay only averages parameters; it never ties
                # two views of the same document, so nothing stops the attacked view drifting away
                # from the clean one. This is the term that actually makes attack augmentation useful,
                # and it is off unless --consistency-kl is set, because it doubles the forward cost on
                # the chunks it touches. In meld_v2 mode we also add MELD v2's smooth Huber margin
                # consistency (L_null) over the scalar contrast logit so low-FPR tails stay invariant.
                l_cons = logits.new_tensor(0.0)
                if a.consistency_kl > 0 and aug_rng.random() < a.consistency_prob:
                    att = [encode_doc(perturb_attack(e["text"], aug_rng)) for e in chunk]
                    _, att_logits = forward_batch(att)
                    l_kl = F.kl_div(
                        F.log_softmax(att_logits, dim=-1),
                        F.softmax(logits.detach(), dim=-1),
                        reduction="batchmean",
                    )
                    if meld_head is not None:
                        z_clean = (logits[:, 1] - logits[:, 0]).detach()
                        z_att = att_logits[:, 1] - att_logits[:, 0]
                        l_cons = l_kl + 0.25 * F.huber_loss(z_att, z_clean, delta=1.0)
                    else:
                        l_cons = l_kl
                # CORAL ordinal loss over edit_level in {0,1,2,3}
                el = torch.tensor([e["edit_level"] for e in chunk], dtype=torch.long, device=dev)
                ord_tgt = torch.stack([(el >= k).float() for k in (1, 2, 3)], dim=1)
                l_ord = F.binary_cross_entropy_with_logits(aux["ordinal"](feat), ord_tgt)

                # Auxiliary writer (AI only), source, procedure
                wy = torch.tensor([w2i[e["writer_family"]] if e["label"] == 1 and e["writer_family"] in w2i else -100
                                   for e in chunk], dtype=torch.long, device=dev)
                sy = torch.tensor([s2i.get(e["source"], 0) for e in chunk], dtype=torch.long, device=dev)
                py = torch.tensor([p2i.get(e["procedure"], 0) for e in chunk], dtype=torch.long, device=dev)
                l_w = F.cross_entropy(aux["writer"](feat), wy, ignore_index=-100) if (wy >= 0).any() else logits.new_tensor(0.0)
                l_s = F.cross_entropy(aux["source"](feat), sy)
                l_p = F.cross_entropy(aux["proc"](feat), py)

                # Stop-grad humanizer/light-edit probe
                hy = torch.tensor([1 if e["procedure"] in ("light_edit", "antislop") else 0
                                   for e in chunk], dtype=torch.long, device=dev)
                l_hum = F.cross_entropy(aux["humanizer"](feat.detach()), hy)

                lv = log_vars.clamp(-4.0, 4.0)
                task_losses = (l_bin, l_ord, l_w, l_s, l_p)
                total_micro = sum(
                    0.5 * torch.exp(-lv[idx]) * tl + 0.5 * lv[idx]
                    for idx, tl in enumerate(task_losses)
                ) + 0.1 * l_hum + a.consistency_kl * l_cons

                (total_micro / len(micro_chunks)).backward()
                step_loss_val += float(total_micro.detach()) / len(micro_chunks)

            # Pairwise margin + Top-Push tail step on clean pair subset (2 pairs = 4 docs)
            if a.loss_mode == "rank_toppush":
                tail_rows = [e for e in flat[i:i + min(span, 4)]]
                if len(tail_rows) >= 2:
                    t_enc = [encode_doc(e["text"]) for e in tail_rows]
                    _, t_logits = forward_batch(t_enc)
                    t_y = torch.tensor([e["label"] for e in tail_rows], dtype=torch.long, device=dev)
                    l_pair, l_pauc = compute_rank_toppush_loss(
                        t_logits, t_y, [e["pair"] for e in tail_rows]
                    )
                    (0.5 * l_pair + 0.5 * l_pauc).backward()
                    step_loss_val += float((0.5 * l_pair + 0.5 * l_pauc).detach())

            if ddp:
                sync_ddp_grads(ddp_modules, world_size)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            if ema_head is not None:
                with torch.no_grad():
                    for pe, p in zip(ema_head.parameters(), primary_head.parameters()):
                        pe.lerp_(p, 1.0 - a.ema_decay)
                    for pe, p in zip(ema_pool.parameters(), pool.parameters()):
                        pe.lerp_(p, 1.0 - a.ema_decay)
            step += 1
            losses.append(step_loss_val)

            if step == 1 and is_main:
                if meld_head is not None:
                    moved = float((meld_head.proj.weight.detach() - primary_w0).abs().max())
                    anc_moved = float((meld_head.human_anchors.detach() - anchors_w0).abs().max())
                    print(f"  meld_head moved {moved:.3e} (anchors {anc_moved:.3e}) after step 1", flush=True)
                    if not (moved > 0 and anc_moved > 0):
                        raise RuntimeError("meld_head or human_anchors did not move after step 1")
                else:
                    moved = float((head.weight.detach() - primary_w0).abs().max())
                    print(f"  head moved {moved:.3e} after step 1", flush=True)
                    if not moved > 0:
                        raise RuntimeError("head did not move after step 1")
            if step % 10 == 0 and is_main:
                rate = step / max(1e-9, time.time() - t0)
                print(f"  ep{ep} step {step}/{total_steps} loss {step_loss_val:.4e} "
                      f"{rate:.3f} steps/s peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                      flush=True)
            if a.max_steps and step >= a.max_steps:
                stop = True
                break
        if stop:
            break

    if ddp:
        dist.barrier()
    if not is_main:
        dist.destroy_process_group()
        return 0

    # Save adapters + v5 heads BEFORE evaluation
    v5_cfg = {
        "base": a.base, "half": a.half, "maxlen": maxlen, "attn_mode": a.attn_mode,
        "loss_mode": a.loss_mode, "lora_r": a.lora_r, "lora_alpha": a.lora_alpha,
        "lora_target_modules": target_modules,
        "head_mode": a.head_mode,
        "num_human_anchors": a.num_human_anchors,
        "tqm_rho": a.tqm_rho,
        "contrast_clip": a.contrast_clip,
        "writers": writers, "sources": sources, "procedures": procs,
    }
    if meld_head is not None:
        v5_cfg["meld_style_dim"] = meld_head.style_dim
    blob = build_checkpoint_blob(
        lora_state=model.state_dict(),
        pool=pool,
        head=head,
        aux=aux,
        log_vars=log_vars,
        v5_cfg=v5_cfg,
        seed=a.seed,
        base=a.base,
        meld_head=meld_head,
    )
    torch.save(blob, os.path.join(out_dir, "adapters.pt"))

    @torch.no_grad()
    def score_texts(texts: list[str], infer_bs: int = 8) -> tuple[list[float], list[float]]:
        model.eval(); pool.eval(); head.eval(); aux.eval()
        if meld_head is not None:
            meld_head.eval()
        stride = max(1, a.half // 2)
        all_wins, win_counts = [], []
        for t in texts:
            ids_all = tok(t, add_special_tokens=False)["input_ids"]
            n_t = len(ids_all)
            if n_t <= a.half:
                all_wins.append(encode_doc(t))
                win_counts.append(1)
            else:
                cnt = 0
                st = 0
                while st < n_t:
                    all_wins.append(encode_doc(t, start_tok=st, limit_tok=a.half))
                    cnt += 1
                    if st + a.half >= n_t:
                        break
                    st += stride
                win_counts.append(cnt)

        feats, bin_chunks = [], []
        for i in range(0, len(all_wins), infer_bs):
            feat_b, logit_b = forward_batch(all_wins[i:i + infer_bs])
            feats.append(feat_b.cpu())
            bin_chunks.append(logit_b.cpu())
        feats_t = torch.cat(feats, dim=0)
        bin_logits = torch.cat(bin_chunks, dim=0)
        ord_probs = torch.sigmoid(aux["ordinal"](feats_t.to(dev))).mean(dim=-1).cpu()

        p_bin, p_ord, idx = [], [], 0
        for wc in win_counts:
            ml = bin_logits[idx:idx + wc].mean(dim=0, keepdim=True)
            p_bin.append(float(torch.softmax(ml, -1)[0, 1]))
            p_ord.append(float(ord_probs[idx:idx + wc].mean()))
            idx += wc
        return p_bin, p_ord

    log = {
        "run": a.run, "seed": a.seed, "epochs": a.epochs, "v5_config": v5_cfg,
        "steps": step, "train_seconds": round(time.time() - t0, 1),
        "loss_first": losses[0] if losses else None,
        "loss_last": sum(losses[-10:]) / max(1, len(losses[-10:])),
        "val_groups": sorted(val_groups),
        "val_group_count": len(val_groups),
        "evals": {},
    }
    if val:
        vp, vord = score_texts([e["text"] for e in val])
        log["val"] = metrics([e["label"] for e in val], vp)
        log["val_ordinal"] = metrics([e["label"] for e in val], vord)

    os.makedirs(os.path.join(out_dir, "evals"), exist_ok=True)
    for name in [n.strip() for n in a.evals.split(",") if n.strip()]:
        path = os.path.join(a.data_dir, f"{name}.jsonl")
        if not os.path.exists(path):
            print(f"SKIP {name}: {path} missing", flush=True)
            continue
        rows = jsonl(path)
        scores, ord_scores = score_texts([r.get("text", "") for r in rows])
        labels = [r.get("label", 0 if name.startswith("hardpool") else None) for r in rows]
        log["evals"][name] = metrics(labels, scores)
        with open(os.path.join(out_dir, "evals", f"{name}.json"), "w") as f:
            json.dump({
                "run": a.run, "seed": a.seed, "eval": name,
                "rows": [
                    {"id": r.get("id"), "label": l, "score": float(s),
                     "ordinal_score": float(os_),
                     "source": r.get("source") or (r.get("meta") or {}).get("source"),
                     "meta": r.get("meta")}
                    for r, l, s, os_ in zip(rows, labels, scores, ord_scores)
                ],
            }, f)
        print(f"scored {name}: {log['evals'][name]}", flush=True)

    with open(os.path.join(out_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    if ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
