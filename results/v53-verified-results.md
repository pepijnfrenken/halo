# ARGOS v5.3 — verified results, head by head

Everything below is recomputed from the score dumps pulled off the Modal volume for
`v53-halo-8b-s17` (the submitted checkpoint), or read directly from their metric
blocks. Nothing here is copied from an earlier summary.

Date: 2026-12-12. Checkpoint trained 2026-12-11 on H200, app `ap-N1dkvuevTRekpcRucZ25lU`.

## Which head is which — read this before quoting any number

The checkpoint has three score heads and they are **not** interchangeable:

| key | definition | role |
|---|---|---|
| `score` | `softmax(meld_v2 logits)[:,1]` = `sigmoid(doc_score)` | binary "is AI" head |
| `ordinal_score` | `mean(sigmoid(ord_logits))` | mean edit severity |
| `ord_p_ai` | `sigmoid(ord_logits[0])` = P(edit_level >= 1) | **the declared primary head for this submission** |

The promotion table in `results/v53-phase-b-4b-vs-8b.md` quotes **Cell 1 RAID AUROC
0.9840 and T@1% 0.8759 / T@0.1% 0.7832**, and those are the **binary `score` head**.
I reproduced them exactly (`0.983979`, `0.8759`, `0.7832`) from the 1,170-row full
dump using the production rule. They are correct — but they are not `ord_p_ai`.

On the trimmed pools, which are the only dumps that carry `ord_p_ai`, the primary
head scores **0.9817 RAID AUROC / T@1% 0.8858 / T@0.1% 0.7940**. The difference from
the binary head is small but real, and the submission must not blur the two.

There is also a **pool difference**, not just a head difference:

- full pool: `eval_raid_v4`, n = 1,170 (572 AI / 598 human)
- trimmed pool: n = 1,121, bar from `human_v2_canon`, n = 6,015

## RAID-v4, full pool (n = 1,170) — binary head, independently recomputed

| head | bar @1% | T@1% | bar @0.1% | T@0.1% | realised FPR @1% |
|---|---:|---:|---:|---:|---:|
| `score` (binary) | 0.879658 | **0.8759** | 0.997113 | **0.7832** | 0.0084 |
| `ordinal_score` | 0.535613 | 0.8934 | 0.991754 | 0.6643 | 0.0084 |

Recomputed AUROC on this pool: `score` **0.983979**, `ordinal_score` **0.981906**.

## Trimmed pools — `ord_p_ai`, the declared primary head

Bar taken from `human_v2_canon` (n = 6,015). All values straight from the dumps.

| eval | n | AUROC | T@1% | T@0.1% | rate >= 0.5 |
|---|---:|---:|---:|---:|---:|
| `eval_raid_v4` | 1,121 | 0.981710 | 0.885768 | 0.794007 | 0.4371 |
| `eval_editlens_canon` | 4,016 | 0.999934 | 0.998513 | 0.983152 | 0.5095 |
| `eval_pipeline_v5_canon` | 1,562 | 0.989468 | 0.920615 | 0.728553 | 0.4930 |

## False-positive behaviour on human-only pools — `ord_p_ai`

| pool | n | rate >= 0.5 |
|---|---:|---:|
| `human_v2_canon` | 6,015 | **0.0224** (2.24%) |
| `hardpool2_eval_canon2` | 2,000 | **0.0090** (0.90%) |
| sealed pre-2020 (40,000) | 36,225 non-abstaining | **0.0125** (5 / 40,000) |

For comparison, the same three pools under the binary head: 0.0284, 0.0130, 0.0200.

## Sealed pre-2020 corpus (40,000 documents) — all three heads pass

Recomputed from the 40,000-row dump I pulled (`data/calib_sealed_pre2020_v3.jsonl`
plus the scored `...__calib_sealed_pre2020_v3.json`). 3,775 rows abstain under the
60-token rule, leaving 36,225 scored.

| head | bar | pooled FP | rate | 95% upper | FineWeb | Gutenberg | StackExchange |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ord_p_ai` | 0.981175 | **5 / 40,000** | 0.0125% | 0.0263% | 3 | 0 | 2 |
| `ordinal_score` | 0.989295 | 6 / 40,000 | 0.0150% | 0.0296% | 3 | 0 | 3 |
| `score` (bin) | 0.997216 | 8 / 40,000 | 0.0200% | 0.0361% | 4 | 0 | 4 |

Source sizes: FineWeb 20,016 / Gutenberg 9,992 / StackExchange 9,992.

Note the *scored* subset behaves very differently from the whole: on the 36,225
non-abstaining rows the rate >= 0.5 is 1.25%, because abstention removes almost all
of the short human documents that score high. **A 5/40,000 figure is a corpus-level
claim, not a per-document guarantee**, and a demo should not imply otherwise.

## Unseen generators (trimmed where available)

| eval | AUROC | note |
|---|---:|---|
| `eval_unseen_v5_true` (Gemma) | 0.9999 | T@1% 1.0000 |
| `eval_unseen_phi4` (Phi-4) | 0.9552 | frozen @0.1% = 224/300 |
| `eval_raid_attacks_canon` | 0.9986 | drop of 0.0014 vs clean |

## Honest gaps

- **One seed only.** `s23` and `s29` were killed by Modal's spend cap at step ~1,706/2,764
  (62%), after charging $25.15 and $25.03, and wrote no `adapters.pt`. There is no
  3-seed mean or standard deviation. Do not claim one.
- **Light edits at a 0.1% bar: 38.1%** (56/147), against a 60% stretch bar.
- **Phi-4 at a frozen 0.1% bar: 224/300.**
- The 40,000-document false-positive corpus contains **no AI text**, so AUROC is
  undefined there; only the false-positive rate is meaningful.
- `ord_p_ai` does not exist in the older full-pool dumps, so the primary head can
  only be reported on the trimmed pools and the sealed corpus.

## Provenance

- Dumps: `runs/_pull/v53-halo-8b-s17/v5_evals_trimmed/` (5 files) and
  `runs/_pull/v53-halo-8b-s17/evals/` (11 files), pulled from Modal volume `argos`.
- Training corpus: `data/pairs_v53_expanded.jsonl` (12,511 rows) and
  `data/paired_hn_r1r2_vllm.jsonl` (2,530 rows). **Not** the older `data/pairs_v5.jsonl`.
- Halo image: `public.ecr.aws/whitecircle/halo:hopper-1.3.1`.
- Train time: 25,794 s = 7.16 GPU-hours on one H200, 2,764 steps.
