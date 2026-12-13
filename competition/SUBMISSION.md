# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-8B-Base`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@pepijnfrenken`
- Branch of the public fork that holds the final code: `argos-v53`

## What changed and why

Most AI-text detectors train on full-document generation, so they score lightly edited human prose near zero. ARGOS post-trains `Qwen/Qwen3-8B-Base` with Halo 1.3.1 using rank-16 LoRA (`alpha=32`) and adds three custom heads over the merged hidden states: `AttentionMeanPool`, a multi-anchor `MeldV2Head` with top-quantile pooling (`rho=0.25`) across eight human register anchors, and a CORAL ordinal head. Training uses 15,041 human/AI pairs across six edit procedures with procedure balancing, a hard-negative tail push, and KL consistency under homoglyph/paraphrase attack augmentation. The declared score is `ord_p_ai = sigmoid(ord_logits[0])`, which targets edit level >= 1 rather than mean edit severity.

## Result

Single training seed (`seed: 17`, H200, 25,794 s / 7.16 GPU-hours, eager bf16 with TF32 disabled, Halo 1.3.1 image). Base-model NLL baselines are `null` until the pinned judge rerun executes `eval_competition.py` on both checkpoints.

- `eval_raid_v4` (`ord_p_ai`, trimmed `n=1,121`, bar from `human_v2_canon` `n=6,015`): AUROC `0.981710`, T@1% `0.885768`, T@0.1% `0.794007`.
- `eval_editlens_canon` (`ord_p_ai`, `n=4,016`): AUROC `0.999934`, T@0.1% `0.983152` (gated benchmark, not redistributed).
- `eval_pipeline_v5_canon` (`ord_p_ai`, `n=1,562`): AUROC `0.989468`, T@1% `0.920615`.
- `eval_raid_v4` (binary `score` head, full pool `n=1,170`): AUROC `0.983979`, T@1% `0.875874`, T@0.1% `0.783217`.
- Human-only tail (`ord_p_ai`): `2.24%` (`human_v2_canon >= 0.5`), `0.90%` (`hardpool2_eval_canon2 >= 0.5`), and `5/40,000` on sealed pre-2020 prose at bar `0.981175` (`36,225` non-abstaining; `3,775` abstain `<60` tokens).
- Generalisation & robustness (binary `score` head): Gemma-2 AUROC `0.999900`, Phi-4 AUROC `0.955200` (`224/300` at frozen 0.1% bar), `eval_raid_attacks_canon` AUROC `0.998600`.

## How to reproduce

```bash
python competition/eval_competition.py --model PinoCookie/argos-v53-halo-8b-s17@2035c58be2e67701283219c2097dc89afb110dc4 --eval-data https://huggingface.co/datasets/PinoCookie/argos-v53-data/resolve/1e19f084c9deebda13750f8224cac62e3fe67ea4/eval_raid_v4.jsonl --seed 17 --out result.json --merge-lora --score-key ord_p_ai
```

Needs 1 H200 GPU (about 27 minutes; runs cleanly on Halo 1.3.1 with no installs or tokens). The same command evaluates the pinned `Qwen/Qwen3-8B-Base` baseline via negative mean token NLL.

## What it builds on

- [whitecircle/halo](https://github.com/whitecircle/halo) 1.3.1 (training framework)
- [MELD v2](https://arxiv.org/abs/2605.06903) (multi-anchor style-space and Top-Quantile Mean head design)
- [Qwen/Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) (base model, Apache-2.0)
- [RAID](https://github.com/liamdugan/raid) (Dugan et al., ACL 2024, MIT, evaluation data and baseline)

## Limits

Only seed 17 completed (seeds 23 and 29 stopped at 62% on Modal's spend limit), so no cross-seed variance is measured. The 40,000-document sealed corpus has no AI text and abstains on 3,775 short documents, making `5/40,000` a corpus-level rate rather than a per-document guarantee. Light-edit recall at a 0.1% FPR bar is `38.1%` (56/147), and frozen Phi-4 recall is `224/300`. Third-party rights in the training pairs were not re-cleared per document for redistribution; a 4,000-row rights-cleared human set is included, while its paired AI half lacked GPU budget. Not a plagiarism or authorship proof.

## Acknowledgment

- Rules read and accepted by: `@pepijnfrenken`, 2026-12-13
