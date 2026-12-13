# Standalone competition evaluation

This directory is safe to copy into a clean Halo competition fork. It has no imports
from `scripts/`, no Modal dependency, no API credentials, and no install step.
It expects the Halo image to already contain torch, transformers, peft and
huggingface_hub. Compatibility with that image and final GPU timings are **not yet verified**.

```sh
python competition/eval_competition.py --model Qwen/Qwen3-4B-Base@BASE_COMMIT --eval-data https://huggingface.co/datasets/OWNER/EVAL/resolve/DATA_COMMIT/eval_raid_v4.jsonl --seed 17 --out baseline.json --merge-lora --score-key ord_p_ai
python competition/eval_competition.py --model OWNER/ARGOS@MODEL_COMMIT --eval-data https://huggingface.co/datasets/OWNER/EVAL/resolve/DATA_COMMIT/eval_raid_v4.jsonl --seed 17 --out trained.json --merge-lora --score-key ord_p_ai
```

Replace the model and seed only. The same entry point dispatches both sides.
`--seeds 17,23,29` repeats inference on the same checkpoint. To measure three
training seeds, invoke the command on the three corresponding checkpoint repos.
Do not claim that inference repeats are independent training runs.

## Evaluation policy

Primary: pooled AUROC in `[0,1]`, tie credit 0.5, all documents included (coverage 1).
Base score: negative mean autoregressive token NLL, higher means more AI-like.
No fitted detector, labels, sampling, perturbations or trained adapter are used.
Base tokens are scored once with preceding context; context default 1024.
Trained: mean window logits then `sigmoid(ordinal_logit[0])` for `ord_p_ai`.
Exact original pool and MELD equations are vendored in `heads.py`.
Repeat2 copy-2 masks, sliding windows and bidirectional masks match the existing scorer.
Both paths apply the vendored production normalizer before tokenization.
No short-text abstention or label-dependent filtering; inputs must be nonempty,
and the base scorer needs at least two tokens.

T@1% and T@0.1% use the sorted human scores and strict `>` without interpolation.
Small samples can produce zero observed FPs; this is not PAC certification.
Frozen metrics are `null` unless `--calib-data` supplies disjoint human-only public
JSONL. That optional asset must be identical for both models. Never fit a frozen
bar on the evaluation humans or include private EditLens/calibration material.

JSON includes one primary `value`, dataset byte SHA256, resolved Hub model revision,
scorer, threshold policy and per-seed metrics. No timings or raw texts enter JSON.
Deterministic eager attention/BF16 with TF32 disabled is requested; exact values
across hardware/software versions still require reproduction. Pin asset commits,
Halo image tag/digest and base revision in final exports; record environment versions.

## Model export and publication gates

Required together: `adapter_model.safetensors`, `adapter_config.json`, `adapters.pt`,
`v5_config.json`, tokenizer files. Incomplete exports fail closed. The JSON config
must exactly match the one in `adapters.pt`. `torch.load(weights_only=True)` avoids
unrestricted pickle execution. Generic AutoModel+PEFT alone does not load the detector.
All Hub calls pass `token=False`; credentialed model refs and eval URLs are rejected.

Current drafts intentionally contain empty/null placeholders and `final_review: false`.
`submission.upstream.yaml` is the live template fetched Dec 10, 2026.
Choose the original Halo base commit from the real fork setup, not this ARGOS repo.
Do not make the private repository public: its history contains unapproved raw text.
Publish only a clean fork after user approval and all rights/reproduction gates pass.

CPU checks:
```sh
python -m unittest tests/test_competition_eval.py -v
python -m competition.audit_provenance --data-dir data --out-dir competition
```
