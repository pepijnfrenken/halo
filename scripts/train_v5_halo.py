#!/usr/bin/env python3
"""ARGOS v5 trainer integrated with White Circle's Halo (`whitecircle/halo`).

Composes Halo's `DistributedTrainerMixin` with HuggingFace `Trainer` so ARGOS v5 runs inside
Halo's Hopper/Blackwell container stack (`public.ecr.aws/whitecircle/halo:hopper-1.3.1` /
`blackwell-1.3.1`) with Halo's distributed runtime, YAML configuration, and `torchrun`/FSDP2
machinery, while preserving every ARGOS v5 detection mechanism:
  - `repeat2` (copy-2 pooling over [half : L]) and `bidirectional` 4D causal unmasking
  - `AttentionMeanPool` + MELD auxiliary heads (`ordinal` CORAL, `writer`, `source`, `proc`,
    stop-gradient `humanizer`) balanced by homoscedastic `log_vars`
  - Optional `MeldV2Head` (M learned human register anchors, bounded contrasts, TQM pooling)
  - Pair-aware batching + `rank_toppush` (paired margin + LogSumExp Top-Push partial-AUC tail)
  - Online RAID `perturb_attack` + clean/attacked consistency KL (+ MELD v2 Huber margin)
  - `human_group()` leak-free train/val split and `adapters.pt` output compatible with
    `scripts/score_adapter_v5.py` unchanged.

Usage:
  python scripts/train_v5_halo.py --config /vol/runs/v5-s17/halo_config.yaml
  torchrun --standalone --nproc_per_node=2 scripts/train_v5_halo.py --config halo_config.yaml
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import inspect
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_v5_cluster import (  # noqa: E402
    build_aux_vocabs,
    build_checkpoint_blob,
    build_meld_v2_head,
    build_v5_modules,
    compute_rank_toppush_loss,
    jsonl,
    load_v5_pairs,
    metrics,
    perturb_attack as _legacy_perturb_attack,
    select_lora_target_modules,
)
from score_adapter_v5 import canonicalise_text


HOMOGLYPH_BRANCH_PROB = 0.2
HOMOGLYPH_CHAR_FRACTION = 0.15
HOMOGLYPH_VARIANTS = {
    "A": ("\u0410", "\u0391"), "B": ("\u0412", "\u0392"), "C": ("\u0421",),
    "E": ("\u0415", "\u0395"), "H": ("\u041d", "\u0397"), "I": ("\u0406", "\u0399"),
    "K": ("\u041a", "\u039a"), "M": ("\u041c", "\u039c"), "N": ("\u039d",),
    "O": ("\u041e", "\u039f"), "P": ("\u0420", "\u03a1"), "T": ("\u0422", "\u03a4"),
    "X": ("\u0425", "\u03a7"), "Y": ("\u0423", "\u03a5"),
    "a": ("\u0430", "\u03b1"), "c": ("\u0441",), "e": ("\u0435",), "i": ("\u0456", "\u03b9"),
    "o": ("\u043e", "\u03bf"), "p": ("\u0440", "\u03c1"), "x": ("\u0445", "\u03c7"), "y": ("\u0443",),
}


def _perturb_homoglyph(text: str, rng: random.Random) -> str:
    """Replace sampled Latin letters only; preserve existing non-Latin text and layout."""
    eligible = [(i, ch) for i, ch in enumerate(text) if ch in HOMOGLYPH_VARIANTS]
    if not eligible:
        return text
    count = max(1, round(len(eligible) * HOMOGLYPH_CHAR_FRACTION))
    chars = list(text)
    for i, char in rng.sample(eligible, count):
        chars[i] = rng.choice(HOMOGLYPH_VARIANTS[char])
    return "".join(chars)


def perturb_attack(text: str, rng: random.Random) -> str:
    """Add a genuine mixed-script branch to the four existing RAID-style attacks."""
    if len(text.split(" ")) < 6:
        return text
    if rng.random() < HOMOGLYPH_BRANCH_PROB:
        # These letters survive NFKC, so the attacked twin remains distinct from its teacher.
        return _perturb_homoglyph(text, rng)
    return _legacy_perturb_attack(text, rng)


def procedure_weights(rows, max_weight=3.0):
    """Capped inverse frequencies over AI procedure/edit-level strata."""
    if max_weight <= 0:
        raise ValueError("max_proc_weight must be positive")
    counts = defaultdict(int)
    for row in rows:
        if row["label"] == 1:
            counts[(row["procedure"], row["edit_level"])] += 1
    n = sum(counts.values())
    return {key: min(max_weight, n / (len(counts) * count)) for key, count in counts.items()}


def group_accumulation(groups, grad_accum, bs=1, target_batch_docs=0, world_size=1):
    mean_docs = sum(map(len, groups)) / max(1, len(groups))
    target = target_batch_docs or grad_accum * bs * world_size
    accum = max(1, math.ceil(target / max(1, mean_docs * bs * world_size)))
    return accum, mean_docs, accum * mean_docs * bs * world_size


def dual_head_consistency(clean_logits, attacked_logits, clean_ord, attacked_ord, meld=False):
    """Detached clean teacher constrains primary and deployed ordinal detection logits."""
    import torch
    import torch.nn.functional as F
    loss = F.kl_div(F.log_softmax(attacked_logits, -1),
                    F.softmax(clean_logits.detach(), -1), reduction="batchmean")
    teacher = torch.sigmoid(clean_ord[:, 0].detach())
    student = attacked_ord[:, 0]
    # Bernoulli KL, not cross-entropy (zero when clean and attacked agree).
    loss = loss + (teacher * (F.logsigmoid(clean_ord[:, 0].detach()) - F.logsigmoid(student))
                   + (1 - teacher) * (F.logsigmoid(-clean_ord[:, 0].detach())
                                      - F.logsigmoid(-student))).mean()
    if meld:
        loss = loss + 0.25 * F.huber_loss(attacked_logits[:, 1] - attacked_logits[:, 0],
                                         (clean_logits[:, 1] - clean_logits[:, 0]).detach())
    return loss


class HumanTailBank:
    """Bounded, detached cross-microbatch detection margins for both deployed heads."""

    def __init__(self, size=128, margin=0.0, beta=2.0):
        if size < 0 or beta <= 0:
            raise ValueError("tail_bank_size must be nonnegative and tail_beta positive")
        self.size, self.margin, self.beta = size, margin, beta
        self.ai = self.human = None

    def loss(self, binary_logits, ord_logits, labels, update=True):
        import torch
        import torch.nn.functional as F
        z = torch.stack((binary_logits[:, 1] - binary_logits[:, 0], ord_logits[:, 0]), dim=1)
        human, ai = z[labels == 0], z[labels == 1]
        total = z.sum() * 0.0
        def hinge(x):
            return F.softplus(self.beta * x).square().mean() / self.beta ** 2
        if human.numel():
            total = total + hinge(human - self.margin)
            if self.ai is not None and self.ai.numel():
                total = total + hinge(human - torch.quantile(self.ai.to(z), 0.1, dim=0) + self.margin)
        if ai.numel() and self.human is not None and self.human.numel():
            total = total + hinge(torch.quantile(self.human.to(z), 0.9, dim=0) - ai + self.margin)
        if update and self.size:
            for name, current in (("ai", ai), ("human", human)):
                if current.numel():
                    old = getattr(self, name)
                    recent = current.detach().clone()
                    if old is not None:
                        recent = torch.cat((old.to(recent), recent))
                    setattr(self, name, recent[-self.size:].detach())
        return total

# Keys accepted in a Halo YAML config file (mapped onto CLI parser defaults).
HALO_YAML_KEYS = {
    "no_canonicalise", "tail_push_weight", "tail_margin", "tail_bank_size", "tail_beta",
    "balance_procedures", "max_proc_weight", "target_batch_docs",
    "pairs",
    "paired_hn",
    "hn_repeat",
    "run",
    "base",
    "model_name_or_path",
    "seed",
    "epochs",
    "num_train_epochs",
    "limit",
    "lr",
    "learning_rate",
    "bs",
    "per_device_train_batch_size",
    "grad_accum",
    "gradient_accumulation_steps",
    "half",
    "attn_mode",
    "attn_implementation",
    "loss_mode",
    "head_mode",
    "num_human_anchors",
    "tqm_rho",
    "contrast_clip",
    "lora_r",
    "lora_alpha",
    "freeze_router",
    "lora_include_experts",
    "attack_aug_prob",
    "ema_decay",
    "consistency_kl",
    "consistency_prob",
    "max_steps",
    "out_root",
    "data_dir",
    "evals",
    "ep_size",
    "tp_size",
}

_YAML_ALIASES = {
    "model_name_or_path": "base",
    "num_train_epochs": "epochs",
    "learning_rate": "lr",
    "per_device_train_batch_size": "bs",
    "gradient_accumulation_steps": "grad_accum",
}


def build_halo_yaml_dict(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a canonical Halo-compatible YAML config dictionary for an ARGOS v5 run."""
    return {
        **{k: cfg.get(k, v) for k, v in {
            "no_canonicalise": False, "tail_push_weight": 0.0, "tail_margin": 0.0,
            "tail_bank_size": 128, "tail_beta": 2.0, "balance_procedures": False,
            "max_proc_weight": 3.0, "target_batch_docs": 0}.items()},
        "method": "argos_v5_classification",
        "model_name_or_path": cfg["base"],
        "attn_implementation": cfg.get("attn_implementation", "sdpa"),
        "use_peft": True,
        "lora_r": int(cfg.get("lora_r", 16)),
        "lora_alpha": int(cfg.get("lora_alpha", 32)),
        "freeze_router": bool(cfg.get("freeze_router", False)),
        "lora_include_experts": bool(cfg.get("lora_include_experts", False)),
        "pairs": cfg["pairs"],
        "paired_hn": cfg.get("paired_hn", ""),
        "hn_repeat": int(cfg.get("hn_repeat", 1)),
        "run": cfg["run"],
        "seed": int(cfg.get("seed", 17)),
        "num_train_epochs": int(cfg.get("epochs", 2)),
        "limit": int(cfg.get("limit", 0)),
        "learning_rate": float(cfg.get("lr", 8e-5)),
        "per_device_train_batch_size": int(cfg.get("bs", 1)),
        "gradient_accumulation_steps": int(cfg.get("grad_accum", 16)),
        "half": int(cfg.get("half", 1024)),
        "attn_mode": cfg.get("attn_mode", "repeat2"),
        "loss_mode": cfg.get("loss_mode", "ce"),
        "head_mode": cfg.get("head_mode", "standard"),
        "num_human_anchors": int(cfg.get("num_human_anchors", 8)),
        "tqm_rho": float(cfg.get("tqm_rho", 0.25)),
        "contrast_clip": float(cfg.get("contrast_clip", 30.0)),
        "attack_aug_prob": float(cfg.get("attack_aug_prob", 0.15)),
        "ema_decay": float(cfg.get("ema_decay", 0.0)),
        "consistency_kl": float(cfg.get("consistency_kl", 0.0)),
        "consistency_prob": float(cfg.get("consistency_prob", 0.5)),
        "max_steps": int(cfg.get("max_steps", 0)),
        "out_root": cfg.get("out_root", "runs"),
        "data_dir": cfg.get("data_dir", "data"),
        "evals": cfg.get("evals", "eval_raid_v4"),
        "ep_size": int(cfg.get("ep_size", 1)),
        "tp_size": int(cfg.get("tp_size", 1)),
    }


def dump_halo_yaml(cfg: dict[str, Any], path: str | Path) -> Path:
    """Write a Halo YAML config file (uses PyYAML when installed, JSON-compatible YAML fallback)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = build_halo_yaml_dict(cfg)
    try:
        import yaml  # type: ignore

        text = yaml.safe_dump(payload, sort_keys=False)
    except ImportError:
        # JSON is valid YAML 1.2 so Halo/PyYAML always parses it cleanly.
        text = json.dumps(payload, indent=2) + "\n"
    out.write_text(text, encoding="utf-8")
    return out


def load_halo_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a Halo YAML config and normalize aliased keys for the CLI parser."""
    raw_text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        raw = yaml.safe_load(raw_text) or {}
    except ImportError:
        raw = json.loads(raw_text)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in Halo config {path}, got {type(raw).__name__}")

    normalized: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in HALO_YAML_KEYS:
            continue
        target = _YAML_ALIASES.get(k, k)
        normalized[target] = v
    return normalized


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ARGOS v5 trainer powered by White Circle Halo")
    ap.add_argument("--no-canonicalise", action="store_true")
    ap.add_argument("--tail-push-weight", type=float, default=0.0)
    ap.add_argument("--tail-margin", type=float, default=0.0)
    ap.add_argument("--tail-bank-size", type=int, default=128)
    ap.add_argument("--tail-beta", type=float, default=2.0)
    ap.add_argument("--balance-procedures", action="store_true")
    ap.add_argument("--max-proc-weight", type=float, default=3.0)
    ap.add_argument("--target-batch-docs", type=int, default=0)
    ap.add_argument("--config", default="", help="Halo YAML config file (CLI flags override YAML)")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--paired-hn", default="")
    ap.add_argument("--hn-repeat", type=int, default=1)
    ap.add_argument("--run", default="")
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--attn-implementation", default="sdpa",
                    help="HF attention backend (e.g. sdpa, flash_attention_2)")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--half", type=int, default=1024)
    ap.add_argument("--attn-mode", choices=["repeat2", "bidirectional"], default="repeat2")
    ap.add_argument("--loss-mode", choices=["rank_toppush", "ce"], default="ce")
    ap.add_argument("--head-mode", choices=["standard", "meld_v2"], default="standard")
    ap.add_argument("--num-human-anchors", type=int, default=8)
    ap.add_argument("--tqm-rho", type=float, default=0.25)
    ap.add_argument("--contrast-clip", type=float, default=30.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--freeze-router", action="store_true")
    ap.add_argument("--lora-include-experts", action="store_true")
    ap.add_argument("--attack-aug-prob", type=float, default=0.15)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--consistency-kl", type=float, default=0.0)
    ap.add_argument("--consistency-prob", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--evals", default="eval_raid_v4")
    ap.add_argument("--ep-size", type=int, default=1, help="Halo expert-parallel size (MoE)")
    ap.add_argument("--tp-size", type=int, default=1, help="Halo tensor-parallel size")
    ap.add_argument("--push-to-hub", default="", help="optional HF Hub repo ID to upload hf_export/")
    ap.add_argument("--hub-private", action="store_true", default=True,
                    help="create private HF Hub repo when --push-to-hub is set (default: True)")
    return ap


def parse_args_with_config(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args with optional `--config <halo.yaml>` defaults (CLI flags win)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="")
    known, _ = pre.parse_known_args(argv)

    ap = build_arg_parser()
    if known.config:
        yaml_defaults = load_halo_yaml_config(known.config)
        ap.set_defaults(**yaml_defaults)

    args = ap.parse_args(argv)
    if not args.pairs:
        ap.error("--pairs is required (via CLI or --config YAML)")
    if not args.run:
        ap.error("--run is required (via CLI or --config YAML)")
    if args.tail_push_weight < 0 or args.tail_bank_size < 0 or args.tail_beta <= 0:
        ap.error("tail weight/size must be nonnegative and beta positive")
    if args.max_proc_weight <= 0 or args.target_batch_docs < 0:
        ap.error("max_proc_weight must be positive and target_batch_docs nonnegative")
    return args


def warmup_kwargs_for_training_args(training_args_cls, ratio: float = 0.05) -> dict[str, float]:
    """Return `warmup_steps=ratio` on transformers v5+ or `warmup_ratio=ratio` on v4."""
    params = inspect.signature(training_args_cls.__init__).parameters
    if "warmup_ratio" in params:
        return {"warmup_ratio": ratio}
    return {"warmup_steps": ratio}


def render_competition_model_card(
    *,
    run: str,
    base: str,
    seed: int,
    head_mode: str,
    loss_mode: str,
    attn_mode: str,
    lora_r: int,
    lora_alpha: int,
    train_seconds: float,
    steps: int,
    gpu: str = "",
    val_metrics: dict[str, Any] | None = None,
    val_ordinal_metrics: dict[str, Any] | None = None,
    eval_metrics: dict[str, Any] | None = None,
    platform: str = "",
) -> str:
    """Render a White Circle Halo Competition model card (`README.md`) for `hf_export/`."""
    val_auroc = (val_metrics or {}).get("auroc")
    val_ord_auroc = (val_ordinal_metrics or {}).get("auroc")
    lines = [
        "---",
        f"base_model: {base}",
        "license: apache-2.0",
        "tags:",
        "  - white-circle-halo",
        "  - halo-competition",
        "  - argos",
        "  - ai-text-detection",
        "  - peft",
        "  - lora",
        "---",
        "",
        f"# ARGOS v5 ({run}) — White Circle Halo Competition Submission",
        "",
        "This model was post-trained for the **White Circle Halo Competition** (`ft-hf` track, Modal partner track)",
        "using **White Circle Halo 1.3.1** (`DistributedTrainerMixin`, `public.ecr.aws/whitecircle/halo:hopper-1.3.1`)",
        f"on {platform} cloud GPUs." if platform else "on Modal cloud GPUs.",
        "",
        "## Training Summary",
        "",
        f"- **Base model (`extra.model`):** `{base}`",
        f"- **Run ID:** `{run}`",
        f"- **Seed:** `{seed}`",
        f"- **Head mode:** `{head_mode}` | **Loss mode:** `{loss_mode}` | **Attention mode:** `{attn_mode}`",
        f"- **LoRA:** `r={lora_r}`, `alpha={lora_alpha}`",
        f"- **Steps:** `{steps}` | **Wall-clock:** `{train_seconds / 60.0:.2f} min` ({train_seconds:.1f}s)",
    ]
    if gpu:
        lines.append(f"- **Hardware:** {platform or 'Modal'} `{gpu}`")
    if val_auroc is not None:
        lines.append(f"- **Held-out val AUROC (binary):** `{val_auroc:.4f}`")
    if val_ord_auroc is not None:
        lines.append(f"- **Held-out val AUROC (ordinal):** `{val_ord_auroc:.4f}`")
    if eval_metrics:
        lines.extend(["", "## Inline Evaluation Metrics", ""])
        for name, m in sorted(eval_metrics.items()):
            auroc = m.get("auroc")
            t1 = m.get("tpr@1%")
            rate = m.get("rate_ge_0.5")
            lines.append(f"- `{name}`: auroc={auroc}, tpr@1%={t1}, rate>=0.5={rate}")
    lines.extend([
        "",
        "## Included Artifacts",
        "",
        "- `adapter_model.safetensors` + `adapter_config.json`: Standard PEFT LoRA adapter weights",
        "- Tokenizer files (`tokenizer.json`, `tokenizer_config.json`, etc.)",
        "- `adapters.pt` + `v5_config.json`: Full ARGOS v5 checkpoint (LoRA + `AttentionMeanPool` / `MeldV2Head` + MELD auxiliary heads)",
        "- `halo_config.yaml`: Exact Halo training recipe",
        "",
        "## Scoring with ARGOS",
        "",
        "```bash",
        f"python scripts/score_adapter_v5.py --run {run} --merge-lora \\",
        "  --evals eval_raid_canon,eval_editlens_canon,hardpool2_eval,eval_human_v2",
        "```",
        "",
    ])
    return "\n".join(lines)


def _import_halo_runtime():
    """Import Halo's distributed trainer primitives (returns None tuple if Halo is absent)."""
    try:
        from halo.distributed.parallelism_config import ParallelismConfig
        from halo.entrypoints.script import with_distributed_teardown
        from halo.runtime.collectives import barrier
        from halo.runtime.ranks import is_global_main_process
        from halo.trainers.distributed_trainer import DistributedTrainerMixin

        return (
            DistributedTrainerMixin,
            ParallelismConfig,
            is_global_main_process,
            barrier,
            with_distributed_teardown,
        )
    except ImportError:
        return None, None, None, None, None


def _run_training(a: argparse.Namespace) -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    (
        DistributedTrainerMixin,
        ParallelismConfig,
        halo_is_main,
        halo_barrier,
        _,
    ) = _import_halo_runtime()
    using_halo = DistributedTrainerMixin is not None

    def _is_main() -> bool:
        if halo_is_main is not None:
            return bool(halo_is_main())
        return int(os.environ.get("RANK", "0")) == 0

    # `ARGOS_PREFLIGHT_CPU=1` relaxes the CUDA requirement for a one-off end-to-end smoke test of
    # the platform plumbing (config parsing, dataset build, LoRA attach, export, scoring) on a
    # tiny model. It never enables bf16 and never runs a real recipe; production launches leave
    # it unset and keep the hard CUDA gate below.
    preflight_cpu = os.environ.get("ARGOS_PREFLIGHT_CPU", "").strip() == "1"
    if not torch.cuda.is_available() and not preflight_cpu:
        print("FATAL: no CUDA device visible", flush=True)
        return 2
    if preflight_cpu and not torch.cuda.is_available():
        print("PREFLIGHT: no CUDA; running the plumbing smoke test on CPU in fp32", flush=True)

    rank = int(os.environ.get("RANK", "0"))
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    aug_rng = random.Random(a.seed + 1000 * max(0, rank))
    maxlen = 2 * a.half

    ex, skipped = load_v5_pairs(a.pairs, a.limit)
    if skipped and _is_main():
        print(f"skipped {skipped} pairs with passed_gate=False", flush=True)

    # Leak-free split strictly by HUMAN DOCUMENT before appending hard negatives.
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
            for _, rows in hn_by_pair.items():
                train_pairs.append(rows)
        if _is_main():
            print(f"added {len(hn_by_pair)} paired hard negatives x{a.hn_repeat}", flush=True)

    writers, sources, procs, w2i, s2i, p2i = build_aux_vocabs(ex, hn_ex)

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # transformers 5.x (in Halo images) prefers `dtype=`; fall back to `torch_dtype=` on 4.x.
    # A preflight CPU run cannot do bf16 matmuls made for CUDA, so it loads fp32 instead.
    load_dtype = torch.float32 if preflight_cpu and not torch.cuda.is_available() else torch.bfloat16
    load_kwargs: dict[str, Any] = {"attn_implementation": a.attn_implementation}
    try:
        backbone = AutoModelForCausalLM.from_pretrained(
            a.base, dtype=load_dtype, **load_kwargs
        )
    except TypeError:
        backbone = AutoModelForCausalLM.from_pretrained(
            a.base, torch_dtype=load_dtype, **load_kwargs
        )

    target_modules = select_lora_target_modules(
        backbone.config,
        freeze_router=a.freeze_router,
        include_experts=a.lora_include_experts,
    )
    if _is_main():
        print(
            f"ARGOS v5 Halo trainer: using_halo={using_halo} base={a.base} "
            f"loss_mode={a.loss_mode} head_mode={a.head_mode} lora_targets={target_modules}",
            flush=True,
        )

    backbone = get_peft_model(
        backbone,
        LoraConfig(
            r=a.lora_r,
            lora_alpha=a.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        ),
    )
    if a.freeze_router:
        for name, param in backbone.named_parameters():
            if "router" in name or name.endswith(".gate.weight"):
                param.requires_grad = False
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.enable_input_require_grads()
    backbone.config.use_cache = False

    hidden_size = backbone.config.hidden_size
    pool, head, aux, log_vars = build_v5_modules(hidden_size, len(writers), len(sources), len(procs))
    meld_head = None
    if a.head_mode == "meld_v2":
        meld_head = build_meld_v2_head(
            hidden_size,
            num_human_anchors=a.num_human_anchors,
            tqm_rho=a.tqm_rho,
            contrast_clip=a.contrast_clip,
        )

    class ArgosV5Model(nn.Module):
        """Unified nn.Module so Halo DistributedTrainerMixin / HF Trainer manages all params."""

        def __init__(self, peft_backbone, pool_mod, head_mod, aux_mod, log_vars_param, meld_mod=None):
            super().__init__()
            self.backbone = peft_backbone
            self.pool = pool_mod.float()
            self.head = head_mod.float()
            self.aux = aux_mod.float()
            self.log_vars = nn.Parameter(log_vars_param.detach().float())
            self.meld_head = meld_mod.float() if meld_mod is not None else None
            self.config = peft_backbone.config

        @property
        def body(self):
            return self.backbone.base_model.model.model

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            pool_mask: torch.Tensor,
            attn_mode: str = "repeat2",
        ):
            if attn_mode == "bidirectional":
                bsz, width = input_ids.shape
                attn_4d = torch.zeros(
                    (bsz, 1, width, width), dtype=torch.bfloat16, device=input_ids.device
                )
                attn_4d = attn_4d.masked_fill(attention_mask[:, None, None, :] == 0, -1e4)
                h = self.body(input_ids=input_ids, attention_mask=attn_4d).last_hidden_state
            else:
                h = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            h_fp32 = h.float()
            feat = self.pool(h_fp32, pool_mask)
            logits = self.meld_head(h_fp32, pool_mask) if self.meld_head is not None else self.head(feat)
            return feat, logits

    wrapper = ArgosV5Model(backbone, pool, head, aux, log_vars, meld_head)

    def encode_doc(text: str, start_tok: int = 0, limit_tok: int | None = None):
        if not a.no_canonicalise:
            text = canonicalise_text(text)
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

    def collate_encoded(enc_items, device):
        width = max(1, max(len(e[0]) for e in enc_items))
        bsz = len(enc_items)
        ids = torch.full((bsz, width), pad_id, dtype=torch.long, device=device)
        pad_mask = torch.zeros((bsz, width), dtype=torch.long, device=device)
        pool_mask = torch.zeros((bsz, width), dtype=torch.float32, device=device)
        for k, (seq, half_len, _) in enumerate(enc_items):
            seq_len = len(seq)
            if seq_len == 0:
                pad_mask[k, 0] = 1
                pool_mask[k, 0] = 1.0
                continue
            ids[k, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
            pad_mask[k, :seq_len] = 1
            if a.attn_mode == "repeat2":
                c2_start = min(half_len, seq_len - 1)
                pool_mask[k, c2_start:seq_len] = 1.0
            else:
                pool_mask[k, :seq_len] = 1.0
        return ids, pad_mask, pool_mask

    # Pair-grouped dataset: each item is a human+mirror pair group so rank_toppush always
    # receives matched pairs inside the same micro-batch/step without splitting human/AI.
    rng.shuffle(train_pairs)

    class PairGroupDataset(Dataset):
        def __init__(self, pair_groups: list[list[dict]]):
            self.pair_groups = pair_groups

        def __len__(self) -> int:
            return len(self.pair_groups)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return {"rows": self.pair_groups[idx]}

    def pair_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
        flat_rows = [row for feat in features for row in feat["rows"]]
        return {"rows": flat_rows}

    out_dir = os.path.join(a.out_root, a.run)
    os.makedirs(out_dir, exist_ok=True)
    dump_halo_yaml(vars(a), os.path.join(out_dir, "halo_config.yaml"))

    trainer_bases = (DistributedTrainerMixin, Trainer) if using_halo else (Trainer,)
    proc_weights = procedure_weights([r for g in train_pairs for r in g], a.max_proc_weight)
    tail_bank = HumanTailBank(a.tail_bank_size, a.tail_margin, a.tail_beta)
    task_log = []

    class ArgosHaloTrainer(*trainer_bases):  # type: ignore[misc]
        """ARGOS v5 multi-task / MELD v2 / rank_toppush trainer on White Circle's Halo."""

        SUPPORTS_CP = False
        SUPPORTS_HYBRID_CP = False

        def __init__(self, *args_t, parallelism_config=None, **kwargs_t):
            if using_halo:
                dist_kwargs = self._init_distributed_config(
                    kwargs_t,
                    training_args=kwargs_t.get("args"),
                    parallelism_config=parallelism_config,
                    model=kwargs_t.get("model"),
                )
                super().__init__(*args_t, **dist_kwargs)
                self._configure_distributed_modes()
            else:
                super().__init__(*args_t, **kwargs_t)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            rows = inputs["rows"]
            unwrapped = model.module if hasattr(model, "module") else model
            dev = next(unwrapped.parameters()).device

            # Pass 1 is always clean; augmentation never contaminates the teacher.
            enc = [encode_doc(e["text"]) for e in rows]
            ids, pad_mask, pool_mask = collate_encoded(enc, dev)
            feat, logits = model(
                input_ids=ids,
                attention_mask=pad_mask,
                pool_mask=pool_mask,
                attn_mode=a.attn_mode,
            )

            y = torch.tensor([e["label"] for e in rows], dtype=torch.long, device=dev)
            clean_logits = logits
            clean_ord = unwrapped.aux["ordinal"](feat)
            ord_logits = clean_ord

            l_cons = logits.new_tensor(0.0)
            if a.consistency_kl > 0 and aug_rng.random() < a.consistency_prob:
                att_enc = [encode_doc(perturb_attack(e["text"], aug_rng)) for e in rows]
                a_ids, a_pad, a_pool = collate_encoded(att_enc, dev)
                att_feat, att_logits = model(
                    input_ids=a_ids,
                    attention_mask=a_pad,
                    pool_mask=a_pool,
                    attn_mode=a.attn_mode,
                )
                l_cons = dual_head_consistency(clean_logits, att_logits, clean_ord,
                                               unwrapped.aux["ordinal"](att_feat),
                                               meld=unwrapped.meld_head is not None)
            elif a.attack_aug_prob > 0:
                augmented = [perturb_attack(e["text"], aug_rng)
                             if aug_rng.random() < a.attack_aug_prob else e["text"] for e in rows]
                s_ids, s_pad, s_pool = collate_encoded([encode_doc(t) for t in augmented], dev)
                feat, logits = model(input_ids=s_ids, attention_mask=s_pad,
                                     pool_mask=s_pool, attn_mode=a.attn_mode)
                ord_logits = unwrapped.aux["ordinal"](feat)

            weights = logits.new_tensor([
                proc_weights.get((e["procedure"], e["edit_level"]), 1.0)
                if a.balance_procedures and e["label"] == 1 else 1.0 for e in rows])
            l_bin = (F.cross_entropy(logits, y, reduction="none") * weights).mean()

            el = torch.tensor([e["edit_level"] for e in rows], dtype=torch.long, device=dev)
            ord_tgt = torch.stack([(el >= k).float() for k in (1, 2, 3)], dim=1)
            l_ord = (F.binary_cross_entropy_with_logits(ord_logits, ord_tgt,
                                                       reduction="none").mean(dim=1) * weights).mean()
            l_tail = (tail_bank.loss(clean_logits, clean_ord, y) if a.tail_push_weight > 0
                      else logits.new_tensor(0.0))

            wy = torch.tensor(
                [w2i[e["writer_family"]] if e["label"] == 1 and e["writer_family"] in w2i else -100
                 for e in rows],
                dtype=torch.long,
                device=dev,
            )
            sy = torch.tensor([s2i.get(e["source"], 0) for e in rows], dtype=torch.long, device=dev)
            py = torch.tensor([p2i.get(e["procedure"], 0) for e in rows], dtype=torch.long, device=dev)
            l_w = (
                F.cross_entropy(unwrapped.aux["writer"](feat), wy, ignore_index=-100)
                if (wy >= 0).any()
                else logits.new_tensor(0.0)
            )
            l_s = F.cross_entropy(unwrapped.aux["source"](feat), sy)
            l_p = F.cross_entropy(unwrapped.aux["proc"](feat), py)

            hy = torch.tensor(
                [1 if e["procedure"] in ("light_edit", "antislop") else 0 for e in rows],
                dtype=torch.long,
                device=dev,
            )
            l_hum = F.cross_entropy(unwrapped.aux["humanizer"](feat.detach()), hy)

            lv = unwrapped.log_vars.clamp(-4.0, 4.0)
            task_losses = (l_bin, l_ord, l_w, l_s, l_p)
            total_loss = (
                sum(0.5 * torch.exp(-lv[idx]) * tl + 0.5 * lv[idx] for idx, tl in enumerate(task_losses))
                + 0.1 * l_hum
                + a.consistency_kl * l_cons
                + a.tail_push_weight * l_tail
            )

            if a.loss_mode == "rank_toppush" and len(rows) >= 2:
                l_pair, l_pauc = compute_rank_toppush_loss(
                    logits, y, [e["pair"] for e in rows]
                )
                total_loss = total_loss + 0.5 * l_pair + 0.5 * l_pauc

            task_log.append({"step": int(self.state.global_step),
                             "loss_bin": float(l_bin.detach()), "loss_ord": float(l_ord.detach()),
                             "loss_tail": float(l_tail.detach()), "loss_kl": float(l_cons.detach()),
                             "human_max_ord_logit": float(clean_ord[y == 0, 0].detach().max()) if (y == 0).any() else None,
                             "human_max_bin_logit": float((clean_logits[y == 0, 1] - clean_logits[y == 0, 0]).detach().max()) if (y == 0).any() else None,
                             "effective_docs": len(rows)})
            return (total_loss, logits) if return_outputs else total_loss

    primary_w0 = (
        wrapper.meld_head.proj.weight.detach().clone()
        if wrapper.meld_head is not None
        else wrapper.head.weight.detach().clone()
    )
    anchors_w0 = (
        wrapper.meld_head.human_anchors.detach().clone()
        if wrapper.meld_head is not None
        else None
    )

    class HeadMovementGuardCallback(TrainerCallback):
        def __init__(self):
            self.checked = False

        def on_step_end(self, args, state, control, model=None, optimizer=None, **kwargs):
            # HF cosine warmup starts at lr=0 on step 1; wait for step >= 2 (first non-zero LR step).
            if self.checked or state.global_step < 2 or model is None:
                return
            self.checked = True
            if not _is_main():
                return
            unwrapped = model.module if hasattr(model, "module") else model
            if unwrapped.meld_head is not None:
                moved = float(
                    (unwrapped.meld_head.proj.weight.detach().cpu() - primary_w0).abs().max()
                )
                anc_moved = float(
                    (unwrapped.meld_head.human_anchors.detach().cpu() - anchors_w0).abs().max()
                )
                print(
                    f"  meld_head moved {moved:.3e} (anchors {anc_moved:.3e}) after step {state.global_step}",
                    flush=True,
                )
                if not (moved > 0 and anc_moved > 0):
                    raise RuntimeError(
                        f"meld_head or human_anchors did not move after step {state.global_step}"
                    )
            else:
                moved = float((unwrapped.head.weight.detach().cpu() - primary_w0).abs().max())
                print(f"  head moved {moved:.3e} after step {state.global_step}", flush=True)
                if not moved > 0:
                    raise RuntimeError(f"head did not move after step {state.global_step}")

    ema_head = (
        copy.deepcopy(wrapper.meld_head if wrapper.meld_head is not None else wrapper.head).eval()
        if a.ema_decay > 0
        else None
    )
    ema_pool = copy.deepcopy(wrapper.pool).eval() if a.ema_decay > 0 else None

    class EmaCallback(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            if ema_head is None or ema_pool is None or model is None:
                return
            unwrapped = model.module if hasattr(model, "module") else model
            primary = unwrapped.meld_head if unwrapped.meld_head is not None else unwrapped.head
            dev_p = next(primary.parameters()).device
            ema_head.to(dev_p)
            ema_pool.to(dev_p)
            with torch.no_grad():
                for pe, p in zip(ema_head.parameters(), primary.parameters()):
                    pe.lerp_(p.detach(), 1.0 - a.ema_decay)
                for pe, p in zip(ema_pool.parameters(), unwrapped.pool.parameters()):
                    pe.lerp_(p.detach(), 1.0 - a.ema_decay)

    effective_grad_accum, mean_group_docs, effective_docs = group_accumulation(
        train_pairs, a.grad_accum, a.bs, a.target_batch_docs,
        int(os.environ.get("WORLD_SIZE", "1")))
    _use_cuda = torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=os.path.join(out_dir, "halo_checkpoints"),
        num_train_epochs=a.epochs,
        max_steps=a.max_steps if a.max_steps > 0 else -1,
        per_device_train_batch_size=max(1, a.bs),
        gradient_accumulation_steps=effective_grad_accum,
        learning_rate=a.lr,
        weight_decay=0.01,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        bf16=_use_cuda,
        logging_steps=10,
        save_strategy="no",
        eval_strategy="no",
        report_to=[],
        seed=a.seed,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        **warmup_kwargs_for_training_args(TrainingArguments, ratio=0.05),
    )

    step_timings = []

    class StepTelemetryCallback(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if _use_cuda:
                torch.cuda.synchronize()
            self.started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            if _use_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - self.started
            peak_alloc = int(torch.cuda.max_memory_allocated()) if _use_cuda else 0
            peak_res = int(torch.cuda.max_memory_reserved()) if _use_cuda else 0
            step_timings.append({"step": int(state.global_step), "seconds": elapsed,
                                 "peak_allocated_bytes": peak_alloc,
                                 "peak_reserved_bytes": peak_res})
            if _is_main():
                print(f"step_telemetry step={state.global_step} seconds={elapsed:.6f} "
                      f"peak_allocated_bytes={peak_alloc} "
                      f"peak_reserved_bytes={peak_res}", flush=True)

    callbacks: list[TrainerCallback] = [HeadMovementGuardCallback(), StepTelemetryCallback()]
    if ema_head is not None:
        callbacks.append(EmaCallback())

    trainer_kwargs: dict[str, Any] = {
        "model": wrapper,
        "args": training_args,
        "train_dataset": PairGroupDataset(train_pairs),
        "data_collator": pair_collator,
        "processing_class": tok,
        "callbacks": callbacks,
    }
    if using_halo:
        trainer_kwargs["parallelism_config"] = ParallelismConfig(
            ep_size=a.ep_size,
            tp_size=a.tp_size,
        )

    t0 = time.time()
    trainer = ArgosHaloTrainer(**trainer_kwargs)
    if _use_cuda:
        torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train()
    if _use_cuda:
        torch.cuda.synchronize()
    training_seconds = time.time() - t0
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated()) if _use_cuda else 0
    peak_reserved_bytes = int(torch.cuda.max_memory_reserved()) if _use_cuda else 0
    if halo_barrier is not None:
        halo_barrier()
    if not _is_main():
        return 0

    unwrapped = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    v5_cfg = {
        "canonicalise": not a.no_canonicalise,
        "tail_push_weight": a.tail_push_weight,
        "tail_margin": a.tail_margin,
        "tail_bank_size": a.tail_bank_size,
        "tail_beta": a.tail_beta,
        "balance_procedures": a.balance_procedures,
        "max_proc_weight": a.max_proc_weight,
        "attack_augmentation": {
            "version": "v53_mixed_script_v1",
            "homoglyph_branch_probability": HOMOGLYPH_BRANCH_PROB,
            "eligible_latin_letter_fraction": HOMOGLYPH_CHAR_FRACTION,
            "attack_aug_prob": a.attack_aug_prob,
            "consistency_kl": a.consistency_kl,
            "consistency_prob": a.consistency_prob,
        },
        "base": a.base,
        "half": a.half,
        "maxlen": maxlen,
        "attn_mode": a.attn_mode,
        "loss_mode": a.loss_mode,
        "lora_r": a.lora_r,
        "lora_alpha": a.lora_alpha,
        "lora_target_modules": target_modules,
        "head_mode": a.head_mode,
        "num_human_anchors": a.num_human_anchors,
        "tqm_rho": a.tqm_rho,
        "contrast_clip": a.contrast_clip,
        "writers": writers,
        "sources": sources,
        "procedures": procs,
        "trainer": "halo" if using_halo else "hf_fallback",
    }
    if unwrapped.meld_head is not None:
        v5_cfg["meld_style_dim"] = unwrapped.meld_head.style_dim

    saved_pool = ema_pool if ema_pool is not None else unwrapped.pool
    saved_head = (
        ema_head if (ema_head is not None and unwrapped.meld_head is None) else unwrapped.head
    )
    saved_meld = (
        ema_head if (ema_head is not None and unwrapped.meld_head is not None) else unwrapped.meld_head
    )
    blob = build_checkpoint_blob(
        lora_state=unwrapped.backbone.state_dict(),
        pool=saved_pool,
        head=saved_head,
        aux=unwrapped.aux,
        log_vars=unwrapped.log_vars,
        v5_cfg=v5_cfg,
        seed=a.seed,
        base=a.base,
        meld_head=saved_meld,
    )
    torch.save(blob, os.path.join(out_dir, "adapters.pt"))

    dev = next(unwrapped.parameters()).device

    @torch.no_grad()
    def score_texts(texts: list[str], infer_bs: int = 8) -> tuple[list[float], list[float]]:
        unwrapped.eval()
        stride = max(1, a.half // 2)
        all_wins, win_counts = [], []
        for t in texts:
            if not a.no_canonicalise:
                t = canonicalise_text(t)
            ids_all = tok(t, add_special_tokens=False)["input_ids"]
            n_t = len(ids_all)
            if n_t <= a.half:
                all_wins.append(encode_doc(t))
                win_counts.append(1)
            else:
                cnt, st = 0, 0
                while st < n_t:
                    all_wins.append(encode_doc(t, start_tok=st, limit_tok=a.half))
                    cnt += 1
                    if st + a.half >= n_t:
                        break
                    st += stride
                win_counts.append(cnt)

        feats, bin_chunks = [], []
        for i in range(0, len(all_wins), infer_bs):
            ids, pad_m, pool_m = collate_encoded(all_wins[i:i + infer_bs], dev)
            feat_b, logit_b = unwrapped(ids, pad_m, pool_m, attn_mode=a.attn_mode)
            feats.append(feat_b.cpu())
            bin_chunks.append(logit_b.cpu())
        feats_t = torch.cat(feats, dim=0)
        bin_logits = torch.cat(bin_chunks, dim=0)
        ord_probs = torch.sigmoid(unwrapped.aux["ordinal"](feats_t.to(dev))).mean(dim=-1).cpu()

        p_bin, p_ord, idx = [], [], 0
        for wc in win_counts:
            ml = bin_logits[idx:idx + wc].mean(dim=0, keepdim=True)
            p_bin.append(float(torch.softmax(ml, -1)[0, 1]))
            p_ord.append(float(ord_probs[idx:idx + wc].mean()))
            idx += wc
        return p_bin, p_ord

    log_history = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    log: dict[str, Any] = {
        "step_timings": step_timings,
        "training_loop_seconds": training_seconds,
        "peak_allocated_bytes": peak_allocated_bytes,
        "peak_reserved_bytes": peak_reserved_bytes,
        "gpu_name": torch.cuda.get_device_name() if _use_cuda else "cpu (preflight)",
        "train_group_count": len(train_pairs),
        "train_doc_count": sum(map(len, train_pairs)),
        "steps_per_epoch": math.ceil(math.ceil(len(train_pairs) / max(1, a.bs * int(os.environ.get("WORLD_SIZE", "1")))) / effective_grad_accum),
        "task_history": task_log,
        "mean_group_docs": mean_group_docs,
        "effective_grad_accum": effective_grad_accum,
        "effective_docs": effective_docs,
        "run": a.run,
        "seed": a.seed,
        "epochs": a.epochs,
        "trainer": "halo" if using_halo else "hf_fallback",
        "v5_config": v5_cfg,
        "steps": int(train_result.global_step),
        "train_seconds": round(time.time() - t0, 1),
        "loss_first": log_history[0] if log_history else None,
        "loss_last": log_history[-1] if log_history else None,
        "val_groups": sorted(val_groups),
        "val_group_count": len(val_groups),
        "evals": {},
    }
    # Preserve pilot telemetry before optional validation/export work.
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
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
        with open(os.path.join(out_dir, "evals", f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "run": a.run,
                    "seed": a.seed,
                    "eval": name,
                    "rows": [
                        {
                            "id": r.get("id"),
                            "label": l,
                            "score": float(s),
                            "ordinal_score": float(os_),
                            "source": r.get("source") or (r.get("meta") or {}).get("source"),
                            "meta": r.get("meta"),
                        }
                        for r, l, s, os_ in zip(rows, labels, scores, ord_scores)
                    ],
                },
                f,
            )
        print(f"scored {name}: {log['evals'][name]}", flush=True)

    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)

    # Export HuggingFace-publishable directory (`hf_export/`) for White Circle Halo Competition.
    hf_export_dir = Path(out_dir) / "hf_export"
    hf_export_dir.mkdir(parents=True, exist_ok=True)
    unwrapped.backbone.save_pretrained(str(hf_export_dir))
    tok.save_pretrained(str(hf_export_dir))
    shutil.copy2(os.path.join(out_dir, "adapters.pt"), hf_export_dir / "adapters.pt")
    halo_cfg_src = Path(out_dir) / "halo_config.yaml"
    if halo_cfg_src.exists():
        shutil.copy2(halo_cfg_src, hf_export_dir / "halo_config.yaml")
    (hf_export_dir / "v5_config.json").write_text(json.dumps(v5_cfg, indent=2) + "\n", encoding="utf-8")
    model_card = render_competition_model_card(
        run=a.run,
        base=a.base,
        seed=a.seed,
        head_mode=a.head_mode,
        loss_mode=a.loss_mode,
        attn_mode=a.attn_mode,
        lora_r=a.lora_r,
        lora_alpha=a.lora_alpha,
        train_seconds=log["train_seconds"],
        steps=log["steps"],
        gpu=os.environ.get("ARGOS_MODAL_GPU", ""),
        platform=os.environ.get("ARGOS_PLATFORM", ""),
        val_metrics=log.get("val"),
        val_ordinal_metrics=log.get("val_ordinal"),
        eval_metrics=log.get("evals"),
    )
    (hf_export_dir / "README.md").write_text(model_card, encoding="utf-8")
    print(f"exported HF competition artifacts -> {hf_export_dir}", flush=True)

    if getattr(a, "push_to_hub", ""):
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.create_repo(
            repo_id=a.push_to_hub,
            repo_type="model",
            private=bool(getattr(a, "hub_private", True)),
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(hf_export_dir),
            repo_id=a.push_to_hub,
            repo_type="model",
            commit_message=f"ARGOS v5 Halo Competition submission ({a.run}, seed={a.seed})",
        )
        print(f"pushed hf_export/ -> https://huggingface.co/{a.push_to_hub}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    a = parse_args_with_config(argv)
    _, _, _, _, with_distributed_teardown = _import_halo_runtime()
    if with_distributed_teardown is not None:
        return int(with_distributed_teardown(lambda: _run_training(a))() or 0)
    return _run_training(a)


if __name__ == "__main__":
    raise SystemExit(main())
