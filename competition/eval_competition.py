#!/usr/bin/env python3
"""One evaluator for a public base LM and exported ARGOS. No installs or secrets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from urllib.parse import urlsplit
from urllib.request import urlopen

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition.load_argos import configure_determinism, load_scorer
from competition.canonicalise import canonicalise_text


def read_data(location):
    if location.startswith(("https://", "http://")):
        url = urlsplit(location)
        if (url.scheme != "https" or url.hostname != "huggingface.co"
                or url.username or url.password or url.port or url.query or url.fragment
                or not url.path.startswith("/datasets/")
                or not any(part in url.path.split("/") for part in ("resolve", "raw"))):
            raise ValueError("eval URL must be a token-free public HF dataset raw/resolve URL")
        with urlopen(location, timeout=60) as response:
            final = urlsplit(response.geturl())
            if final.scheme != "https" or not (final.hostname == "huggingface.co"
                    or (final.hostname or "").endswith(".hf.co")
                    or (final.hostname or "").endswith(".huggingface.co")):
                raise ValueError("unexpected HF dataset redirect")
            payload = response.read()
    else:
        payload = Path(location).read_bytes()
    rows = []
    for line_no, line in enumerate(payload.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get("text"), str)
                or not canonicalise_text(row["text"]) or type(row.get("label")) is not int
                or row["label"] not in (0, 1)):
            raise ValueError(f"invalid eval row {line_no}: requires nonempty text and integer label 0/1")
        rows.append(row)
    if not rows:
        raise ValueError("empty evaluation data")
    return rows, hashlib.sha256(payload).hexdigest()


def metric_summary(labels, scores, calibration=None):
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must have equal nonzero length")
    if any(type(y) is not int or y not in (0, 1) for y in labels):
        raise ValueError("labels must be integers 0/1")
    if any(not math.isfinite(s) for s in scores):
        raise ValueError("nonfinite score")
    h = [s for y, s in zip(labels, scores) if y == 0]
    a = [s for y, s in zip(labels, scores) if y == 1]
    if not h or not a:
        raise ValueError("primary AUROC requires both labels")
    ranked = sorted(zip(scores, labels))
    neg_below = area = 0
    i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        nh = sum(y == 0 for _, y in ranked[i:j])
        na = j - i - nh
        area += na * (neg_below + nh / 2)
        neg_below += nh
        i = j
    def bar(humans, fpr):
        if not humans or any(not math.isfinite(s) for s in humans):
            raise ValueError("invalid calibration scores")
        ordered = sorted(humans, reverse=True)
        return ordered[math.floor(fpr * len(ordered))]
    def rates(threshold):
        return {"threshold": threshold, "tpr": sum(s > threshold for s in a) / len(a),
                "fpr": sum(s > threshold for s in h) / len(h)}
    frozen = None if calibration is None else rates(bar(calibration, .001))
    return {"auroc": area / (len(h) * len(a)), "t_at_1pct": rates(bar(h, .01)),
            "t_at_0_1pct": rates(bar(h, .001)), "frozen_0_1pct": frozen,
            "n_human": len(h), "n_ai": len(a)}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="public owner/repo[@commit] or local export")
    parser.add_argument("--eval-data", required=True, help="JSONL path or public HF resolve URL")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--seeds", help="optional comma-separated seeds, e.g. 17,23,29")
    parser.add_argument("--out", required=True)
    parser.add_argument("--score-key", choices=("ord_p_ai", "score", "ordinal_score"), default="ord_p_ai")
    parser.add_argument("--merge-lora", action="store_true")
    parser.add_argument("--calib-data", help="independent public human-only calibration JSONL")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--base-context", type=int, default=1024)
    return parser


def evaluate(args):
    if args.base_context < 2:
        raise ValueError("base context must be >=2")
    rows, digest = read_data(args.eval_data)
    calibration = None
    calibration_hash = None
    if args.calib_data:
        calibration, calibration_hash = read_data(args.calib_data)
        if any(r["label"] != 0 for r in calibration):
            raise ValueError("calibration must contain only humans")
        texts = {canonicalise_text(r["text"]) for r in rows}
        if any(canonicalise_text(r["text"]) in texts for r in calibration):
            raise ValueError("calibration and evaluation overlap")
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be nonempty and unique")
    repeats = []
    for seed in seeds:
        configure_determinism(seed)
        kind, scorer, revision = load_scorer(
            args.model, merge_lora=args.merge_lora, device=args.device, base_context=args.base_context)
        scores = scorer.score([r["text"] for r in rows], args.score_key)
        cal_scores = None if calibration is None else scorer.score(
            [r["text"] for r in calibration], args.score_key)
        metrics = metric_summary([r["label"] for r in rows], scores, cal_scores)
        repeats.append({"seed": seed, "metrics": metrics})
        base_model = getattr(scorer, "base_model", None)
        base_revision = getattr(scorer, "base_revision", None)
        del scorer
    return {"schema": 1, "metric": "pooled_auroc", "unit": "fraction",
            "value": statistics.mean(r["metrics"]["auroc"] for r in repeats),
            "model": args.model, "model_kind": kind, "model_revision": revision,
            "base_model": base_model, "base_revision": base_revision,
            "scorer": args.score_key if kind == "trained" else "negative_mean_token_nll",
            "eval_sha256": digest, "calibration_sha256": calibration_hash,
            "base_context": args.base_context, "merge_lora": args.merge_lora,
            "threshold_policy": "strict >, no interpolation; frozen requires independent calib-data",
            "coverage": 1.0, "repeats": repeats}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = evaluate(args)
        Path(args.out).write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
                                  encoding="utf-8")
    except (ValueError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"pooled_auroc={result['value']:.8f} model_kind={result['model_kind']} repeats={len(result['repeats'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
