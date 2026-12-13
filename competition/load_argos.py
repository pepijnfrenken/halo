"""Self-contained public HF/local ARGOS export loader, with no credential fallback."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

from competition.canonicalise import canonicalise_text

EXPORT_FILES = ("adapter_model.safetensors", "adapter_config.json", "adapters.pt", "v5_config.json")


def split_model_ref(model):
    if Path(model).exists():
        return model, None
    repo, sep, revision = model.partition("@")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("model must be an existing local path or public owner/repo[@revision]")
    if sep and not re.fullmatch(r"[A-Za-z0-9_.-]+", revision):
        raise ValueError("invalid model revision")
    return repo, revision or None


def resolve_model(model):
    """Return (base|trained, local export or public reference, revision).

    An incomplete ARGOS export fails closed, never silently becomes a baseline.
    Every Hub call explicitly disables cached/env credentials.
    """
    repo, revision = split_model_ref(model)
    local = Path(repo)
    if local.exists():
        names = {p.name for p in local.iterdir()} if local.is_dir() else set()
    else:
        from huggingface_hub import HfApi
        info = HfApi(token=False).model_info(repo, revision=revision, token=False)
        names = {f.rfilename for f in info.siblings}
        revision = info.sha
    if names.intersection(EXPORT_FILES):
        missing = set(EXPORT_FILES) - names
        if missing:
            raise ValueError("incomplete ARGOS export: missing " + ", ".join(sorted(missing)))
        if not local.exists():
            from huggingface_hub import snapshot_download
            repo = snapshot_download(repo, revision=revision, token=False,
                                     allow_patterns=list(EXPORT_FILES) + ["tokenizer*", "*.jinja", "special_tokens_map.json"])
        return "trained", repo, revision
    return "base", repo, revision


def configure_determinism(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    import random
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class ArgosScorer:
    def __init__(self, export, *, merge_lora=False, device="auto", **_):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from competition.heads import build_v5_modules, build_meld_v2_head

        folder = Path(export)
        cfg = json.loads((folder / "v5_config.json").read_text(encoding="utf-8"))
        # weights_only avoids arbitrary pickle code execution from a public repository.
        blob = torch.load(folder / "adapters.pt", map_location="cpu", weights_only=True)
        if blob.get("v5_config") != cfg:
            raise ValueError("v5_config.json and adapters.pt configurations differ")
        if cfg.get("attn_mode") not in ("repeat2", "bidirectional"):
            raise ValueError("unsupported attention mode")
        self.cfg = cfg
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(str(folder), token=False, trust_remote_code=False)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        base, base_revision = split_model_ref(cfg["base"])
        base_revision = cfg.get("base_revision") or base_revision
        if not Path(base).exists():
            from huggingface_hub import HfApi
            base_revision = HfApi(token=False).model_info(
                base, revision=base_revision, token=False).sha
        self.base_model, self.base_revision = base, base_revision
        model = AutoModelForCausalLM.from_pretrained(
            base, revision=base_revision, token=False, trust_remote_code=False,
            torch_dtype=self.dtype, attn_implementation="eager")
        model = PeftModel.from_pretrained(model, str(folder), token=False).to(self.device)
        if merge_lora:
            model = model.merge_and_unload()
        model.eval()
        self.model = model
        self.body = model.get_base_model().model if hasattr(model, "get_base_model") else model.model
        self.pool, self.head, self.aux, _ = build_v5_modules(
            model.config.hidden_size, len(cfg["writers"]), len(cfg["sources"]), len(cfg["procedures"]))
        for name in ("pool", "head", "aux"):
            module = getattr(self, name)
            module.load_state_dict(blob[name], strict=True)
            module.to(self.device).float().eval()
        self.meld = None
        mode = cfg.get("head_mode", "standard")
        if mode == "meld_v2":
            self.meld = build_meld_v2_head(
                model.config.hidden_size, int(cfg.get("num_human_anchors", 8)),
                float(cfg.get("tqm_rho", .25)), float(cfg.get("contrast_clip", 30)),
                cfg.get("meld_style_dim"))
            self.meld.load_state_dict(blob["meld_head"], strict=True)
            self.meld.to(self.device).float().eval()
        elif mode != "standard":
            raise ValueError("unsupported head mode")

    def score(self, texts, score_key="ord_p_ai"):
        import torch
        result = []
        half, maximum = int(self.cfg["half"]), int(self.cfg["maxlen"])
        repeat = self.cfg["attn_mode"] == "repeat2"
        size = half if repeat else maximum
        if size < 1 or maximum < 1:
            raise ValueError("invalid checkpoint context length")
        with torch.inference_mode():
            for text in texts:
                tokens = self.tok(canonicalise_text(text), add_special_tokens=False)["input_ids"]
                if not tokens:
                    raise ValueError("empty text after tokenization")
                bins, ords = [], []
                for start in range(0, len(tokens), max(1, size // 2)):
                    chunk = tokens[start:start + size]
                    seq = (chunk + chunk)[:maximum] if repeat else chunk
                    ids = torch.tensor([seq], device=self.device)
                    mask = torch.ones_like(ids)
                    pool_mask = mask.float()
                    if repeat:
                        pool_mask[:, :min(len(chunk), len(seq) - 1)] = 0
                    attention = mask
                    if not repeat:
                        attention = torch.zeros((1, 1, len(seq), len(seq)),
                                                dtype=self.dtype, device=self.device)
                    h = self.body(input_ids=ids, attention_mask=attention,
                                  use_cache=False).last_hidden_state.float()
                    feature = self.pool(h, pool_mask)
                    bins.append(self.meld(h, pool_mask) if self.meld is not None else self.head(feature))
                    ords.append(self.aux["ordinal"](feature))
                    if start + size >= len(tokens):
                        break
                ordinal = torch.stack(ords).mean(0)
                binary = torch.stack(bins).mean(0)
                scores = {"ord_p_ai": torch.sigmoid(ordinal)[0, 0],
                          "ordinal_score": torch.sigmoid(ordinal).mean(),
                          "score": torch.softmax(binary, -1)[0, 1]}
                result.append(float(scores[score_key]))
        return result


class BaseScorer:
    """Zero-shot negative mean token NLL: larger means more likely AI.

    No adapter, classification head, fitted parameters or evaluation labels are used.
    Non-overlapping target blocks retain preceding context and count each token once.
    """
    def __init__(self, model, *, revision=None, device="auto", base_context=1024, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.context = base_context
        self.base_model, self.base_revision = model, revision
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision, token=False, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, token=False, trust_remote_code=False,
            torch_dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
            attn_implementation="eager").to(self.device).eval()
        if self.context > self.model.config.max_position_embeddings:
            raise ValueError("base context exceeds model context")

    def score(self, texts, score_key="ord_p_ai"):
        import torch
        import torch.nn.functional as F
        result = []
        with torch.inference_mode():
            for text in texts:
                ids = self.tok(canonicalise_text(text), add_special_tokens=False)["input_ids"]
                if len(ids) < 2:
                    raise ValueError("base likelihood requires at least two tokens")
                total, count = 0., 0
                stride = max(1, self.context // 2)
                for target in range(1, len(ids), stride):
                    end = min(len(ids), target + stride)
                    start = max(0, end - self.context)
                    seq = torch.tensor([ids[start:end]], device=self.device)
                    logits = self.model(input_ids=seq, use_cache=False).logits[0]
                    offset = target - start
                    loss = F.cross_entropy(logits[offset - 1:-1].float(),
                                           seq[0, offset:], reduction="sum")
                    total += float(loss)
                    count += end - target
                result.append(-total / count)
        return result


def load_scorer(model, **kwargs):
    kind, ref, revision = resolve_model(model)
    scorer = ArgosScorer(ref, **kwargs) if kind == "trained" else BaseScorer(ref, revision=revision, **kwargs)
    return kind, scorer, revision
