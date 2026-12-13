"""Platform-neutral ARGOS v5 Halo training/scoring core.

Every ARGOS v5 mechanism lives in `scripts/train_v5_halo.py` and `scripts/score_adapter_v5.py`;
this module only turns a typed config into the exact argv + environment those scripts expect,
plus the path arithmetic each cloud platform needs. It deliberately has **no** cloud SDK
imports. `modal_v5.py` uses it with a persistent Volume at `/vol` and the Halo ECR image;
cluster callers can reuse the same config validation, command construction, and clean
remote environment without depending on a cloud SDK.
"""
from __future__ import annotations

import json
import os
import shlex
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants shared by every platform adapter
# ---------------------------------------------------------------------------
REMOTE_SCRIPTS_DIR = "/app/scripts"
REMOTE_CODE_DIR = "/app"
VOL_MOUNT = "/vol"
DEFAULT_BASE = "Qwen/Qwen3-4B-Base"
DEFAULT_GPU = "H100"
DEFAULT_TRAINER = "halo"
DEFAULT_TRAIN_EVALS = "eval_raid_v4"
DEFAULT_SCORE_EVALS = (
    "eval_raid_v4,eval_editlens_canon,hardpool2_eval_canon2,"
    "human_v2_canon,eval_pipeline_v5_canon,eval_unseen_v5_canon"
)
DEFAULT_TRAIN_TIMEOUT = 14 * 3600  # 14h cap matching cluster Slurm jobs
DEFAULT_SCORE_TIMEOUT = 4 * 3600   # 4h cap matching run_v5_eval.sh

HALO_HOPPER_REGISTRY = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
HALO_BLACKWELL_REGISTRY = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"

VALID_ATTN_MODES = ("repeat2", "bidirectional")
VALID_LOSS_MODES = ("ce", "rank_toppush")
VALID_HEAD_MODES = ("standard", "meld_v2")
VALID_SCORE_KEYS = ("score", "ordinal_score", "ord_p_ai")
VALID_MODES = ("train", "score", "upload", "download")
VALID_TRAINERS = ("halo", "cluster")
VALID_HALO_IMAGES = ("auto", "hopper", "blackwell")

_REPO_ROOT = Path(__file__).resolve().parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (str(_SCRIPTS_DIR), REMOTE_SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_v5_halo import (  # noqa: E402,F401
    build_halo_yaml_dict,
    dump_halo_yaml,
    load_halo_yaml_config,
)


# ---------------------------------------------------------------------------
# Configuration objects (identical field-for-field on every platform)
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Typed mirror of `scripts/train_v5_halo.py` & `scripts/train_v5_cluster.py` parameters."""

    pairs: str
    run: str
    paired_hn: str = ""
    hn_repeat: int = 1
    base: str = DEFAULT_BASE
    seed: int = 17
    epochs: int = 2
    limit: int = 0
    lr: float = 8e-5
    bs: int = 1
    grad_accum: int = 16
    half: int = 1024
    attn_mode: str = "repeat2"
    attn_implementation: str = "sdpa"
    loss_mode: str = "ce"
    head_mode: str = "standard"
    num_human_anchors: int = 8
    tqm_rho: float = 0.25
    contrast_clip: float = 30.0
    lora_r: int = 16
    lora_alpha: int = 32
    freeze_router: bool = False
    lora_include_experts: bool = False
    attack_aug_prob: float = 0.15
    ema_decay: float = 0.0
    consistency_kl: float = 0.0
    consistency_prob: float = 0.5
    max_steps: int = 0
    no_canonicalise: bool = False
    tail_push_weight: float = 0.0
    tail_margin: float = 0.0
    tail_bank_size: int = 128
    tail_beta: float = 2.0
    balance_procedures: bool = False
    max_proc_weight: float = 3.0
    target_batch_docs: int = 0
    out_root: str = f"{VOL_MOUNT}/runs"
    data_dir: str = f"{VOL_MOUNT}/data"
    evals: str = DEFAULT_TRAIN_EVALS
    trainer: str = DEFAULT_TRAINER
    ep_size: int = 1
    tp_size: int = 1
    push_to_hub: str = ""
    extra_args: str = ""

    def validate(self) -> None:
        if not self.pairs:
            raise ValueError("pairs path is required")
        if not self.run:
            raise ValueError("run name is required")
        if self.trainer not in VALID_TRAINERS:
            raise ValueError(f"trainer must be one of {VALID_TRAINERS}, got {self.trainer!r}")
        if self.attn_mode not in VALID_ATTN_MODES:
            raise ValueError(f"attn_mode must be one of {VALID_ATTN_MODES}, got {self.attn_mode!r}")
        if self.loss_mode not in VALID_LOSS_MODES:
            raise ValueError(f"loss_mode must be one of {VALID_LOSS_MODES}, got {self.loss_mode!r}")
        if self.head_mode not in VALID_HEAD_MODES:
            raise ValueError(f"head_mode must be one of {VALID_HEAD_MODES}, got {self.head_mode!r}")
        if self.num_human_anchors < 1:
            raise ValueError(f"num_human_anchors must be >= 1, got {self.num_human_anchors}")
        if not (0.0 < self.tqm_rho <= 1.0):
            raise ValueError(f"tqm_rho must be in (0, 1], got {self.tqm_rho}")
        if self.contrast_clip <= 0.0:
            raise ValueError(f"contrast_clip must be > 0, got {self.contrast_clip}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.bs < 1 or self.grad_accum < 1:
            raise ValueError(f"bs and grad_accum must be >= 1, got bs={self.bs}, grad_accum={self.grad_accum}")
        if self.ep_size < 1 or self.tp_size < 1:
            raise ValueError(f"ep_size and tp_size must be >= 1, got ep={self.ep_size}, tp={self.tp_size}")
        if self.tail_push_weight < 0 or self.tail_bank_size < 0 or self.tail_beta <= 0:
            raise ValueError("tail weight/size must be nonnegative and beta positive")
        if self.max_proc_weight <= 0 or self.target_batch_docs < 0:
            raise ValueError("max_proc_weight must be positive and target_batch_docs nonnegative")
        if self.trainer != "halo" and (self.tail_push_weight or self.balance_procedures or self.target_batch_docs):
            raise ValueError("v5.3 tail/balancing/document-budget options require --trainer halo")


@dataclass
class ScoreConfig:
    """Typed mirror of `scripts/score_adapter_v5.py` CLI parameters."""

    run: str
    runs_root: str = f"{VOL_MOUNT}/runs"
    data_dir: str = f"{VOL_MOUNT}/data"
    out_dir: str = ""
    evals: str = DEFAULT_SCORE_EVALS
    infer_bs: int = 8
    abstain_below_tokens: int = 60
    calib: str = ""
    score_key: str = "score"
    merge_lora: bool = False
    no_canonicalise: bool = False

    def validate(self) -> None:
        if not self.run:
            raise ValueError("run name is required")
        if self.score_key not in VALID_SCORE_KEYS:
            raise ValueError(f"score_key must be one of {VALID_SCORE_KEYS}, got {self.score_key!r}")
        if self.infer_bs < 1:
            raise ValueError(f"infer_bs must be >= 1, got {self.infer_bs}")


# ---------------------------------------------------------------------------
# GPU / seed / path helpers
# ---------------------------------------------------------------------------
def parse_gpu_count(gpu: str) -> int:
    """Parse GPU count from a Modal-style GPU spec like 'H100', 'B200:2', or 'A100-80GB:4'."""
    spec = (gpu or "").strip()
    if not spec:
        return 1
    if ":" in spec:
        _, count_str = spec.rsplit(":", 1)
        count = int(count_str)
        if count < 1:
            raise ValueError(f"GPU count must be >= 1, got {gpu!r}")
        return count
    return 1


def gpu_type_from_spec(gpu: str) -> str:
    """Normalise a GPU spec to its hardware type: 'H100', 'b200', 'A100-80GB:4' -> 'A100'."""
    spec = (gpu or DEFAULT_GPU).strip().upper()
    if ":" in spec:
        spec = spec.rsplit(":", 1)[0]
    # `A100-80GB` -> `A100`; multi-word names like `RTX-PRO-6000` must keep their hyphens.
    if spec.startswith("A100-"):
        spec = "A100"
    return spec


def select_halo_image_key(gpu: str, halo_image: str = "auto") -> str:
    """Choose `'hopper'` (SM90: H100/H200) or `'blackwell'` (B200/B300/A100) Halo image."""
    choice = (halo_image or "auto").strip().lower()
    if choice not in VALID_HALO_IMAGES:
        raise ValueError(f"halo_image must be one of {VALID_HALO_IMAGES}, got {halo_image!r}")
    if choice != "auto":
        return choice
    gpu_upper = (gpu or DEFAULT_GPU).strip().upper().split(":", 1)[0]
    if gpu_upper.startswith(("B200", "B300", "A100")):
        return "blackwell"
    return "hopper"


def halo_registry_for(gpu: str, halo_image: str = "auto") -> str:
    """Full Halo ECR image URI for a GPU spec."""
    key = select_halo_image_key(gpu, halo_image=halo_image)
    return HALO_BLACKWELL_REGISTRY if key == "blackwell" else HALO_HOPPER_REGISTRY


def parse_seeds(seeds: str | int) -> list[int]:
    """Parse a seed integer or comma-separated seed string like '17,23,29'."""
    if isinstance(seeds, int):
        return [seeds]
    parts = [p.strip() for p in str(seeds).split(",") if p.strip()]
    if not parts:
        raise ValueError("at least one seed is required")
    return [int(p) for p in parts]


def expand_seed_runs(run: str, seeds: list[int]) -> list[tuple[int, str]]:
    """Map `(run, seeds)` to `(seed, run_name)` pairs without name collisions."""
    if not run:
        raise ValueError("run name is required")
    if not seeds:
        raise ValueError("at least one seed is required")
    if "{seed}" in run:
        return [(s, run.format(seed=s)) for s in seeds]
    if len(seeds) == 1:
        return [(seeds[0], run)]
    return [(s, f"{run}-s{s}") for s in seeds]


def resolve_volume_path(path: str, default_subdir: str = "data") -> str:
    """Translate a local relative path or container path into a `/vol/...` path."""
    raw = (path or "").strip()
    if not raw:
        return ""
    norm = raw.replace("\\", "/")
    if norm.startswith(f"{VOL_MOUNT}/") or norm == VOL_MOUNT:
        return norm
    stripped = norm.lstrip("./")
    if stripped.startswith("data/") or stripped.startswith("runs/"):
        return f"{VOL_MOUNT}/{stripped}"
    return f"{VOL_MOUNT}/{default_subdir.strip('/')}/{Path(norm).name}"


def volume_relative_path(vol_path: str) -> str:
    """Convert `/vol/data/foo.jsonl` -> `/data/foo.jsonl` for volume-style APIs."""
    norm = vol_path.replace("\\", "/")
    if norm.startswith(f"{VOL_MOUNT}/"):
        return norm[len(VOL_MOUNT):]
    if norm == VOL_MOUNT:
        return "/"
    return "/" + norm.lstrip("/")


def rebase_volume_path(vol_path: str, old_mount: str = VOL_MOUNT, new_mount: str = VOL_MOUNT) -> str:
    """Rewrite a `/vol/...` path onto a different mount root or per-run work directory."""
    if not vol_path:
        return ""
    norm = vol_path.replace("\\", "/")
    old = old_mount.rstrip("/")
    if norm == old:
        return new_mount.rstrip("/")
    if norm.startswith(old + "/"):
        return new_mount.rstrip("/") + norm[len(old):]
    return norm


def rebase_config(config: dict, path_keys: tuple[str, ...], new_mount: str, old_mount: str = VOL_MOUNT) -> dict:
    """Return a copy of a config dict with every `/vol/...` path field re-rooted at `new_mount`."""
    out = dict(config)
    for key in path_keys:
        value = out.get(key)
        if isinstance(value, str) and value:
            out[key] = rebase_volume_path(value, old_mount=old_mount, new_mount=new_mount)
    return out


TRAIN_PATH_KEYS: tuple[str, ...] = ("pairs", "paired_hn", "out_root", "data_dir")
SCORE_PATH_KEYS: tuple[str, ...] = ("runs_root", "data_dir", "out_dir", "calib")


# ---------------------------------------------------------------------------
# Environment + command construction
# ---------------------------------------------------------------------------
def build_container_env(
    *,
    hf_home: str = f"{VOL_MOUNT}/hf",
    hf_offline: bool = False,
    gpu_spec: str = "",
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess environment variables for running Halo/v5 scripts inside a container."""
    env = dict(base_env if base_env is not None else os.environ)
    env["HF_HOME"] = hf_home
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["USE_HUB_KERNELS"] = "NO"
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if gpu_spec:
        env["ARGOS_PLATFORM_GPU"] = gpu_spec
        # Legacy alias read by older trainers (`train_v5_halo.py`); kept in sync so a
        # recipe written on Modal reports hardware correctly on every platform.
        env["ARGOS_MODAL_GPU"] = gpu_spec
    # Preserve Halo's /workspace on PYTHONPATH while exposing the uploaded scripts dir.
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in ("/workspace", REMOTE_SCRIPTS_DIR, existing_pp) if p]
    env["PYTHONPATH"] = ":".join(dict.fromkeys(pp_parts))
    if hf_offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    return env


#: Variables worth forwarding from the caller into a remote sandbox. Everything else (PATH,
#: LOCALAPPDATA, ...) belongs to the local machine and must never be shipped.
FORWARDED_ENV_VARS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_HUB_ENABLE_HF_TRANSFER",
    "WANDB_API_KEY",
    "WANDB_PROJECT",
)


def build_remote_env(
    *,
    hf_home: str = f"{VOL_MOUNT}/hf",
    hf_offline: bool = False,
    gpu_spec: str = "",
    platform: str = "",
    python_path: str = "",
    extra: dict[str, str] | None = None,
    forward_from: dict[str, str] | None = None,
    include_path: bool = True,
) -> dict[str, str]:
    """Build a *clean* environment for a remote container or sandbox.

    Unlike `build_container_env` (which layers on top of the local `os.environ`, correct inside a
    cloud container that already has the right environment), this starts from nothing and adds
    only what the remote runtime needs. Shipping a Windows `PATH` and `LOCALAPPDATA` into a Linux
    sandbox breaks `sh` quoting and leaks local machine state, so the two are kept separate.
    """
    source = forward_from if forward_from is not None else os.environ
    env: dict[str, str] = {}
    if include_path:
        env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    for name in FORWARDED_ENV_VARS:
        value = (source.get(name) or "").strip()
        if value:
            env[name] = value
    env.update(extra or {})
    env = build_container_env(
        hf_home=hf_home,
        hf_offline=hf_offline,
        gpu_spec=gpu_spec,
        base_env=env,
    )
    if python_path:
        parts = [p for p in python_path.split(":") if p]
        merged = [p for p in (env.get("PYTHONPATH", ""), *parts) if p]
        env["PYTHONPATH"] = ":".join(dict.fromkeys(merged))
    if platform:
        env["ARGOS_PLATFORM"] = platform
    # Halo's /workspace only exists in the Halo images; drop it elsewhere so imports are clean.
    env["PYTHONPATH"] = ":".join(
        p for p in env.get("PYTHONPATH", "").split(":") if p and p != "/workspace"
    )
    return env


def build_train_command(
    cfg: TrainConfig,
    *,
    ngpu: int = 1,
    config_path: str = "",
    script_path: str = "",
    python_bin: str = sys.executable,
) -> list[str]:
    """Build the argv list for `train_v5_halo.py` (default) or `train_v5_cluster.py`."""
    cfg.validate()
    if ngpu < 1:
        raise ValueError(f"ngpu must be >= 1, got {ngpu}")

    if not script_path:
        script_name = "train_v5_halo.py" if cfg.trainer == "halo" else "train_v5_cluster.py"
        script_path = f"{REMOTE_SCRIPTS_DIR}/{script_name}"

    if ngpu > 1:
        cmd = ["torchrun", "--standalone", f"--nproc_per_node={ngpu}", script_path]
    else:
        cmd = [python_bin, script_path]

    if cfg.trainer == "halo":
        if config_path:
            cmd.extend(["--config", config_path])
        else:
            cmd.extend(_halo_cli_args(cfg))
        if cfg.push_to_hub:
            cmd.extend(["--push-to-hub", cfg.push_to_hub])
        if not config_path:
            cmd.extend(_halo_v53_args(cfg))
        if cfg.extra_args.strip():
            cmd.extend(shlex.split(cfg.extra_args))
        return cmd

    cmd.extend(_cluster_cli_args(cfg))
    if cfg.paired_hn:
        cmd.extend(["--paired-hn", cfg.paired_hn, "--hn-repeat", str(cfg.hn_repeat)])
    if cfg.freeze_router:
        cmd.append("--freeze-router")
    if cfg.lora_include_experts:
        cmd.append("--lora-include-experts")
    if cfg.extra_args.strip():
        cmd.extend(shlex.split(cfg.extra_args))
    return cmd


def _halo_cli_args(cfg: TrainConfig) -> list[str]:
    cmd = [
        "--pairs", cfg.pairs,
        "--run", cfg.run,
        "--base", cfg.base,
        "--attn-implementation", cfg.attn_implementation,
        "--seed", str(cfg.seed),
        "--epochs", str(cfg.epochs),
        "--limit", str(cfg.limit),
        "--lr", str(cfg.lr),
        "--bs", str(cfg.bs),
        "--grad-accum", str(cfg.grad_accum),
        "--half", str(cfg.half),
        "--attn-mode", cfg.attn_mode,
        "--loss-mode", cfg.loss_mode,
        "--head-mode", cfg.head_mode,
        "--num-human-anchors", str(cfg.num_human_anchors),
        "--tqm-rho", str(cfg.tqm_rho),
        "--contrast-clip", str(cfg.contrast_clip),
        "--lora-r", str(cfg.lora_r),
        "--lora-alpha", str(cfg.lora_alpha),
        "--attack-aug-prob", str(cfg.attack_aug_prob),
        "--ema-decay", str(cfg.ema_decay),
        "--consistency-kl", str(cfg.consistency_kl),
        "--consistency-prob", str(cfg.consistency_prob),
        "--max-steps", str(cfg.max_steps),
        "--out-root", cfg.out_root,
        "--data-dir", cfg.data_dir,
        "--evals", cfg.evals,
        "--ep-size", str(cfg.ep_size),
        "--tp-size", str(cfg.tp_size),
    ]
    if cfg.paired_hn:
        cmd.extend(["--paired-hn", cfg.paired_hn, "--hn-repeat", str(cfg.hn_repeat)])
    if cfg.freeze_router:
        cmd.append("--freeze-router")
    if cfg.lora_include_experts:
        cmd.append("--lora-include-experts")
    return cmd


def _halo_v53_args(cfg: TrainConfig) -> list[str]:
    cmd: list[str] = []
    for key in ("tail_push_weight", "tail_margin", "tail_bank_size", "tail_beta",
                "max_proc_weight", "target_batch_docs"):
        cmd.extend(["--" + key.replace("_", "-"), str(getattr(cfg, key))])
    if cfg.balance_procedures:
        cmd.append("--balance-procedures")
    if cfg.no_canonicalise:
        cmd.append("--no-canonicalise")
    return cmd


def _cluster_cli_args(cfg: TrainConfig) -> list[str]:
    return [
        "--pairs", cfg.pairs,
        "--run", cfg.run,
        "--base", cfg.base,
        "--seed", str(cfg.seed),
        "--epochs", str(cfg.epochs),
        "--limit", str(cfg.limit),
        "--lr", str(cfg.lr),
        "--bs", str(cfg.bs),
        "--grad-accum", str(cfg.grad_accum),
        "--half", str(cfg.half),
        "--attn-mode", cfg.attn_mode,
        "--loss-mode", cfg.loss_mode,
        "--head-mode", cfg.head_mode,
        "--num-human-anchors", str(cfg.num_human_anchors),
        "--tqm-rho", str(cfg.tqm_rho),
        "--contrast-clip", str(cfg.contrast_clip),
        "--lora-r", str(cfg.lora_r),
        "--lora-alpha", str(cfg.lora_alpha),
        "--attack-aug-prob", str(cfg.attack_aug_prob),
        "--ema-decay", str(cfg.ema_decay),
        "--consistency-kl", str(cfg.consistency_kl),
        "--consistency-prob", str(cfg.consistency_prob),
        "--max-steps", str(cfg.max_steps),
        "--out-root", cfg.out_root,
        "--data-dir", cfg.data_dir,
        "--evals", cfg.evals,
    ]


def build_score_command(
    cfg: ScoreConfig,
    *,
    script_path: str = f"{REMOTE_SCRIPTS_DIR}/score_adapter_v5.py",
    python_bin: str = sys.executable,
) -> list[str]:
    """Build the argv list for `scripts/score_adapter_v5.py`."""
    cfg.validate()
    out_dir = cfg.out_dir or f"{cfg.runs_root.rstrip('/')}/{cfg.run}/v5_evals"
    cmd = [
        python_bin,
        script_path,
        "--run", cfg.run,
        "--runs-root", cfg.runs_root,
        "--data-dir", cfg.data_dir,
        "--out-dir", out_dir,
        "--evals", cfg.evals,
        "--infer-bs", str(cfg.infer_bs),
        "--abstain-below-tokens", str(cfg.abstain_below_tokens),
        "--score-key", cfg.score_key,
    ]
    if cfg.calib:
        cmd.extend(["--calib", cfg.calib])
    if cfg.merge_lora:
        cmd.append("--merge-lora")
    if cfg.no_canonicalise:
        cmd.append("--no-canonicalise")
    return cmd


def shell_join(cmd: list[str]) -> str:
    """POSIX-safe command string (used when a platform runs commands through `sh -c`)."""
    return shlex.join(cmd)


# ---------------------------------------------------------------------------
# Result helpers shared by adapters
# ---------------------------------------------------------------------------
def summarize_score_dumps(out_dir: str, run: str, evals_csv: str) -> dict[str, dict]:
    """Read lightweight summary metrics from written score dumps (no raw rows)."""
    summary: dict[str, dict] = {}
    for name in [e.strip() for e in evals_csv.split(",") if e.strip()]:
        dump_path = Path(out_dir) / f"{run}__{name.rsplit('/', 1)[-1]}.json"
        if not dump_path.exists():
            continue
        data = json.loads(dump_path.read_text(encoding="utf-8"))
        summary[name] = {
            "n": len(data.get("rows", [])),
            "binary": data.get("metrics"),
            "ordinal": data.get("ordinal_metrics"),
            "ord_p_ai": data.get("ord_p_ai_metrics"),
        }
    return summary


def train_result_payload(cfg: TrainConfig, *, gpu: str, ngpu: int, train_seconds: float,
                         config_path: str = "") -> dict:
    """The `run_meta.json` body written after training, before scoring."""
    result: dict = {
        "run": cfg.run,
        "seed": cfg.seed,
        "gpu": gpu,
        "ngpu": ngpu,
        "trainer": cfg.trainer,
        "train_seconds": train_seconds,
        "train_minutes": round(train_seconds / 60.0, 2),
        "adapters_path": f"{cfg.out_root.rstrip('/')}/{cfg.run}/adapters.pt",
        "hf_export_dir": f"{cfg.out_root.rstrip('/')}/{cfg.run}/hf_export",
        "run_log_path": f"{cfg.out_root.rstrip('/')}/{cfg.run}/run.log",
    }
    if config_path:
        result["halo_config_path"] = config_path
    return result


def merge_train_log(result: dict, train_log_path: Path) -> dict:
    """Fold `train_log.json` summaries into the result payload when the trainer wrote one."""
    if train_log_path.exists():
        tlog = json.loads(train_log_path.read_text(encoding="utf-8"))
        for key in ("steps", "loss_first", "loss_last", "val", "val_ordinal"):
            result[key] = tlog.get(key)
    return result


def dataclass_from_dict(cls, payload: dict):
    """Build a dataclass from a dict, ignoring unknown keys from older/newer platforms."""
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in (payload or {}).items() if k in known})


def now() -> float:
    return time.time()
