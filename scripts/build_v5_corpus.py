#!/usr/bin/env python3
"""ARGOS v5 multi-procedure, multi-family corpus & paired hard-negative builder.

Fixes the four data bottlenecks identified in the 2026-12-07 audit:
  1. Breaks the single-pipeline (brief->expand) and single-family (Mistral) monoculture by
     rotating >=5 permissive Apache-2.0/MIT writer families across 5 procedures:
     brief_expand, continue, rewrite, light_edit (retaining 0.15-0.85 overlap), and antislop.
  2. Enforces strict OOD writer separation (Claude, GPT-4, Gemini are forbidden in training).
  3. Implements Pangram-style PAIRED hard-negative mining (`mine-paired`): mines false-positive
     humans from a canonicalised multi-source pool, generates AI mirrors/rewrites of those exact
     FP documents, and adds BOTH arms so the model cannot collapse a register to label 0.
  4. Builds topic-matched paragraph-spliced mixed documents (`splice`) and deduplicates /
     canonicalises / leak-audits (`finalize`) with worst_trivial_acc < 0.85 pooled & per-source.

Usage:
  python scripts/build_v5_corpus.py generate --in data/human_v5.jsonl --out data/pairs_v5_raw.jsonl
  python scripts/build_v5_corpus.py mine-paired --scores runs/s4/pool.json --human-pool data/calib_pool.jsonl --out data/hn_pairs_v5.jsonl
  python scripts/build_v5_corpus.py splice --pairs data/pairs_v5.jsonl --out data/mixed_v5.jsonl --eval-out data/eval_mixed_v5.jsonl
  python scripts/build_v5_corpus.py finalize --src data/pairs_v5_raw.jsonl --out data/pairs_v5.jsonl --exclude-evals data/eval_raid_v4.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v4 import attack_reason
from canonicalise_v2 import canonicalise
from leak_audit import audit
import mirror as M

# Held-out frontier families that MUST NEVER appear in training writers.
FORBIDDEN_WRITER_PATTERNS = (
    "claude", "anthropic", "gpt-4", "gpt4", "chatgpt", "gpt-5", "gpt5",
    "openai/gpt", "gemini", "google/gemini", "o1-", "o3-", "o4-",
)

DEFAULT_V5_WRITERS = (
    "mistral/mistral-large-2512,"
    "mistral/zai-glm-5-3-flash,"
    "mistral/ministral-14b-2512,"
    "freeinference/qwen3.6-35b,"
    "freeinference/deepseek-v4-flash"
)

PROCEDURES = ("brief_expand", "continue", "rewrite", "light_edit", "antislop")

PROCEDURE_META = {
    "brief_expand": {"edit_level": 3, "min_ov": 0.0, "max_ov": 0.15, "min_r": 0.45, "max_r": 1.80},
    "continue":     {"edit_level": 3, "min_ov": 0.0, "max_ov": 0.15, "min_r": 0.40, "max_r": 1.80},
    "rewrite":      {"edit_level": 2, "min_ov": 0.0, "max_ov": 0.50, "min_r": 0.55, "max_r": 1.60},
    "antislop":     {"edit_level": 3, "min_ov": 0.0, "max_ov": 0.50, "min_r": 0.55, "max_r": 1.60},
    "light_edit":   {"edit_level": 1, "min_ov": 0.15, "max_ov": 0.85, "min_r": 0.65, "max_r": 1.35},
}

REWRITE_SYS = (
    "You rewrite a passage in your own words.\n\n"
    "Keep the same content, facts, genre, and length (within 15%). Change the wording and "
    "sentence structure naturally without adding headings, bullet points, or concluding summaries.\n\n"
    "Output only the rewritten passage."
)

CONTINUE_SYS = (
    "You continue a passage of writing.\n\n"
    "Continue it naturally for roughly {n} more words in the exact same genre, register, and voice. "
    "Do not summarise what came before. Do not add headings.\n\n"
    "Output only the continuation, not the original text."
)

LIGHT_EDIT_SYS = (
    "You lightly copy-edit and polish a passage.\n\n"
    "Keep the core structure, voice, and roughly 60-75% of the phrasing while tightening awkward "
    "sentences, fixing grammar, and smoothing transitions. Do not add headings or summaries.\n\n"
    "Output only the edited passage."
)

ANTISLOP_SYS = (
    "You write a document cleanly with zero AI-style cliches.\n\n"
    "Write from the provided brief or source meaning, matching the genre, register, and length. "
    "Be concrete and plain: avoid triads, em-dashes, 'delve/tapestry/testament/underscore', "
    "hollow transitions, and tidy wrap-up paragraphs.\n\n"
    "Output only the document."
)


def norm_sha1(text: str) -> str:
    return hashlib.sha1(" ".join((text or "").split()).encode("utf-8", "replace")).hexdigest()


def ngrams(text: str, n: int = 8) -> set[str]:
    w = (text or "").lower().split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def overlap_rate(a: str, b: str, n: int = 8) -> float:
    gb = ngrams(b, n=n)
    if not gb:
        return 0.0
    return len(ngrams(a, n=n) & gb) / len(gb)


def writer_family(model_name: str) -> str:
    low = model_name.lower()
    # Match on the MODEL, not the routing prefix: "mistral/deepseek-v4-1-flash-1017" is served by the
    # Mistral gateway but is a DeepSeek-family model. Matching the whole string returned "mistral" for
    # it, which reported a single-family corpus and hid exactly the monoculture v5 exists to escape.
    model = low.split("/", 1)[1] if "/" in low else low
    for fam, keys in (
        ("mistral", ("mistral", "ministral", "mixtral")),
        ("qwen", ("qwen",)),
        ("deepseek", ("deepseek",)),
        ("glm", ("glm", "zai-glm")),
        ("gpt-oss", ("gpt-oss",)),
        ("llama", ("llama",)),
        ("gemma", ("gemma",)),
    ):
        if any(k in model for k in keys):
            return fam
    return model.split("/")[-1].split("-")[0].lower()


def check_writers_allowed(writers: list[str]) -> None:
    for w in writers:
        low = w.lower()
        for pat in FORBIDDEN_WRITER_PATTERNS:
            if pat in low:
                raise ValueError(
                    f"FATAL: writer '{w}' matches held-out OOD family pattern '{pat}'. "
                    f"Claude/GPT-4/Gemini must NEVER be used in training corpus generation."
                )


def load_jsonl(path: str) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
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
    return out


def generate_one(human_text: str, proc: str, writer: str, brief_model: str,
                 rng: random.Random) -> tuple[str, str]:
    temp = rng.choice((0.7, 0.85, 0.95, 1.05))
    if proc == "brief_expand":
        brief = M.chat(M.BRIEF_SYS, human_text, brief_model, temp=0.3, max_tokens=1500)
        out = M.chat(M.WRITE_SYS, brief, writer, temp=temp, max_tokens=3500)
        return brief, out
    if proc == "continue":
        n = max(120, min(600, len(human_text.split())))
        out = M.chat(CONTINUE_SYS.format(n=n), human_text, writer, temp=temp, max_tokens=3500)
        return "", out
    if proc == "rewrite":
        out = M.chat(REWRITE_SYS, human_text, writer, temp=temp, max_tokens=3500)
        return "", out
    if proc == "light_edit":
        out = M.chat(LIGHT_EDIT_SYS, human_text, writer, temp=0.6, max_tokens=3500)
        return "", out
    if proc == "antislop":
        brief = M.chat(M.BRIEF_SYS, human_text, brief_model, temp=0.3, max_tokens=1500)
        out = M.chat(ANTISLOP_SYS, brief, writer, temp=temp, max_tokens=3500)
        return brief, out
    raise ValueError(f"unknown procedure: {proc}")


def cmd_generate(a) -> int:
    writers = [w.strip() for w in a.writers.split(",") if w.strip()]
    check_writers_allowed(writers)
    procs = [p.strip() for p in a.procedures.split(",") if p.strip()]
    for p in procs:
        if p not in PROCEDURE_META:
            sys.exit(f"FATAL: unknown procedure '{p}'")

    done = {str(r["id"]) for r in load_jsonl(a.out)}
    docs = load_jsonl(a.inp)
    todo = [d for d in docs if str(d["id"]) not in done][: a.limit]
    print(f"{len(docs)} human docs, {len(done)} already done, {len(todo)} todo", flush=True)
    if not todo:
        return 0

    by_prov = defaultdict(list)
    for w in writers:
        by_prov[w.split("/")[0]].append(w)

    # Interleave by source before assigning provider queues so writers are balanced across sources
    per_src = defaultdict(list)
    for d in todo:
        src = d.get("source") or (d.get("meta") or {}).get("source", "unknown")
        per_src[src].append(d)
    ordered = []
    depth = 0
    while True:
        layer = [pool[depth] for pool in sorted(per_src.values(), key=len) if len(pool) > depth]
        if not layer:
            break
        ordered.extend(layer)
        depth += 1

    provs = sorted(by_prov)
    queues = {p: queue.Queue() for p in provs}
    for i, d in enumerate(ordered):
        proc = procs[i % len(procs)]
        queues[provs[i % len(provs)]].put((d, proc, i))

    lock = threading.Lock()
    stats = Counter()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def worker(prov: str, prov_writers: list[str]):
        rng = random.Random(a.seed + hash(prov) % 1000)
        idx = 0
        while True:
            try:
                d, proc, row_i = queues[prov].get_nowait()
            except queue.Empty:
                return
            w = prov_writers[idx % len(prov_writers)]
            idx += 1
            htext = d.get("text") or d.get("human_text") or ""
            hw = len(htext.split())
            cfg = PROCEDURE_META[proc]
            best = None
            for _ in range(2):
                t0 = time.time()
                try:
                    brief, mtext = generate_one(htext, proc, w, a.brief_model, rng)
                except Exception as e:
                    print(f"  [{prov}] {d['id']} FAIL {type(e).__name__}: {str(e)[:90]}", flush=True)
                    time.sleep(5)
                    continue
                mw = len(mtext.split())
                ratio = mw / max(1, hw)
                ov = overlap_rate(htext, mtext)
                ok = (
                    bool(mtext)
                    and cfg["min_ov"] <= ov <= cfg["max_ov"]
                    and cfg["min_r"] <= ratio <= cfg["max_r"]
                )
                cand = {
                    "brief": brief, "mirror_text": mtext, "mirror_words": mw,
                    "ratio": round(ratio, 3), "overlap": round(ov, 4),
                    "seconds": round(time.time() - t0, 1), "passed_gate": ok,
                }
                best = cand
                if ok:
                    break
            if best is None:
                with lock:
                    stats["failed"] += 1
                continue
            src = d.get("source") or (d.get("meta") or {}).get("source", "unknown")
            rec = {
                "id": d["id"], "human_text": htext, "mirror_text": best["mirror_text"],
                "brief": best["brief"], "brief_model": a.brief_model if best["brief"] else "",
                "write_model": w, "writer_family": writer_family(w),
                "procedure": proc, "edit_level": cfg["edit_level"],
                "is_hard_neg": bool(a.is_hard_neg),
                "human_words": hw, "mirror_words": best["mirror_words"],
                "ratio": best["ratio"], "overlap": best["overlap"],
                "passed_gate": best["passed_gate"],
                "meta": dict(d.get("meta") or {}, source=src, procedure=proc,
                             write_model=w, writer_family=writer_family(w)),
            }
            with lock:
                with open(a.out, "a", encoding="utf-8") as fo:
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["written"] += 1
                stats["passed" if rec["passed_gate"] else "rejected"] += 1
                if stats["written"] % 25 == 0:
                    print(f"  progress: {stats['written']}/{len(ordered)} written "
                          f"(pass={stats['passed']} rej={stats['rejected']} fail={stats['failed']})",
                          flush=True)

    threads = [threading.Thread(target=worker, args=(p, by_prov[p]), daemon=True) for p in provs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"done -> {a.out}: {dict(stats)}", flush=True)
    return 0


def load_excluded_index(paths: list[str]) -> tuple[set[str], dict[str, list[set[str]]]]:
    """Build normalized SHA-1 set and prefix-bucketed 8-gram sets for eval exclusion."""
    hashes: set[str] = set()
    gram_list: list[set[str]] = []
    for p in paths:
        for r in load_jsonl(p):
            for k in ("text", "human_text", "mirror_text"):
                t = r.get(k)
                if not t:
                    continue
                hashes.add(norm_sha1(t))
                g = ngrams(t, n=8)
                if g:
                    gram_list.append(g)
    # Inverted index from 8-gram -> list of gram-sets. Every gram is indexed, not a sample of them:
    # keying on list(g)[:5] meant a query document that shared one of the unindexed grams was never
    # compared to that document at all, so the overlap gate under-reported by construction.
    inv: dict[str, list[set[str]]] = defaultdict(list)
    for g in gram_list:
        for tok in g:
            inv[tok].append(g)
    return hashes, inv


def has_eval_overlap(text: str, hashes: set[str], inv: dict[str, list[set[str]]],
                     thresh: float = 0.40) -> bool:
    if norm_sha1(text) in hashes:
        return True
    g = ngrams(text, n=8)
    if not g:
        return False
    checked = set()
    for tok in g:
        for cand in inv.get(tok, ()):
            cid = id(cand)
            if cid in checked:
                continue
            checked.add(cid)
            if len(g & cand) / len(g) >= thresh:
                return True
    return False


def extract_scores_by_id(score_rows: list[dict], score_key: str = "score") -> dict[str, float]:
    """Extract {id: float(score)} from scored rows using the requested score_key."""
    out: dict[str, float] = {}
    for r in score_rows:
        if score_key not in r or r[score_key] is None:
            raise KeyError(
                f"score row id={r.get('id')!r} missing requested --score-key '{score_key}'"
            )
        out[str(r["id"])] = float(r[score_key])
    return out


def cmd_mine_paired(a) -> int:
    """Select top-K FP human docs from a scored pool, stratified by source, then mirror them."""
    score_key = getattr(a, "score_key", "score")
    with open(a.scores, "r", encoding="utf-8") as f:
        score_blob = json.load(f)
    score_rows = score_blob["rows"] if isinstance(score_blob, dict) else score_blob
    scores_by_id = extract_scores_by_id(score_rows, score_key=score_key)
    pool_rows = load_jsonl(a.human_pool)

    ex_hashes, ex_inv = load_excluded_index(a.exclude_evals)
    by_src = defaultdict(list)
    for r in pool_rows:
        rid = str(r.get("id"))
        if rid not in scores_by_id:
            continue
        t = r.get("text") or r.get("human_text") or ""
        if len(t.split()) < a.min_words or attack_reason(t):
            continue
        if has_eval_overlap(t, ex_hashes, ex_inv, thresh=0.40):
            continue
        src = r.get("source") or (r.get("meta") or {}).get("source", "unknown")
        by_src[src].append((scores_by_id[rid], r))

    n_src = max(1, len(by_src))
    per_src_k = max(1, a.top_k // n_src)
    selected = []
    leftover = []
    for src, items in sorted(by_src.items()):
        items.sort(key=lambda x: -x[0])
        take = items[:per_src_k]
        selected.extend(x[1] for x in take)
        leftover.extend(items[per_src_k:])
        top_sc = take[0][0] if take else 0.0
        bot_sc = take[-1][0] if take else 0.0
        print(f"  mine {src:15s}: {len(take)}/{len(items)} docs ({score_key} range {bot_sc:.4f}..{top_sc:.4f})")

    if len(selected) < a.top_k and leftover:
        leftover.sort(key=lambda x: -x[0])
        need = a.top_k - len(selected)
        selected.extend(x[1] for x in leftover[:need])

    tmp_in = a.out + ".humans.tmp.jsonl"
    with open(tmp_in, "w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"selected {len(selected)} hard-negative humans -> mirroring into {a.out}")

    gen_args = argparse.Namespace(
        inp=tmp_in, out=a.out, limit=len(selected),
        writers=a.writers, brief_model=a.brief_model,
        procedures=a.procedures, seed=a.seed, is_hard_neg=True,
    )
    return cmd_generate(gen_args)


def split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text or "") if len(p.strip().split()) >= 15]
    if len(paras) >= 2:
        return paras
    # Fallback: split at sentence boundaries into ~2-3 paragraph blocks
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text or "") if s.strip()]
    if len(sents) < 4:
        return [text.strip()] if (text or "").strip() else []
    mid = len(sents) // 2
    return [" ".join(sents[:mid]), " ".join(sents[mid:])]


def build_spliced_doc(pair: dict, rng: random.Random) -> dict | None:
    """Create a topic-matched mixed-authorship doc with exact 3-class char spans."""
    h_paras = split_paragraphs(pair.get("human_text", ""))
    ai_paras = split_paragraphs(pair.get("mirror_text", ""))
    if len(h_paras) < 2 or len(ai_paras) < 2:
        return None
    ai_cls = 1 if pair.get("procedure") == "light_edit" else 2
    n_h = rng.randint(1, min(3, len(h_paras)))
    n_a = rng.randint(1, min(3, len(ai_paras)))
    pieces = [(p, 0) for p in h_paras[:n_h]] + [(p, ai_cls) for p in ai_paras[:n_a]]
    rng.shuffle(pieces)
    text_parts, spans = [], []
    cursor = 0
    for idx, (p, cls) in enumerate(pieces):
        if idx > 0:
            text_parts.append("\n\n")
            cursor += 2
        start = cursor
        text_parts.append(p)
        cursor += len(p)
        spans.append({"start": start, "end": cursor, "label": cls})
    full_text = "".join(text_parts)
    frac_ai = sum(s["end"] - s["start"] for s in spans if s["label"] > 0) / max(1, len(full_text))
    return {
        "id": f"mix-{pair['id']}",
        "pair_id": pair["id"],
        "text": full_text,
        "label": 1,
        "edit_level": 1 if frac_ai < 0.50 else 2,
        "spans": spans,
        "meta": {**(pair.get("meta") or {}), "procedure": "spliced_mixed",
                 "frac_ai_chars": round(frac_ai, 3)},
    }


def human_group_key(r: dict) -> str:
    """Stable key for the HUMAN document a pair was mirrored from.

    Bucketing on `id` leaks: after concat, an id is `{human}-{family}-{procedure}`, so the same human
    document mirrored by two writers produces two ids that hash to different buckets. One lands in
    train and its twin in eval, and the split then looks disjoint by id while sharing a human text.
    Prefer the canonicalised human text; fall back to stripping the two appended segments.
    """
    ht = r.get("human_text") or ""
    if ht:
        return norm_sha1(ht)
    return str(r.get("id", "")).rsplit("-", 2)[0]


def cmd_splice(a) -> int:
    rng = random.Random(a.seed)
    rows = [r for r in load_jsonl(a.pairs) if r.get("passed_gate") is not False]
    train_out, eval_out = [], []
    for r in rows:
        doc = build_spliced_doc(r, rng)
        if not doc:
            continue
        bucket = int(hashlib.sha1(human_group_key(r).encode()).hexdigest()[:8], 16) % 10
        if bucket == 0 and len(eval_out) < a.eval_limit:
            eval_out.append(doc)
        elif len(train_out) < a.limit:
            train_out.append(doc)

    with open(a.out, "w", encoding="utf-8") as f:
        for d in train_out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(a.eval_out, "w", encoding="utf-8") as f:
        for d in eval_out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"spliced: {len(train_out)} train -> {a.out}, {len(eval_out)} held-out eval -> {a.eval_out}")
    return 0


def cmd_finalize(a) -> int:
    rows = []
    for p in a.src:
        rows.extend(load_jsonl(p))
    print(f"in: {len(rows)} pairs from {a.src}")

    ex_hashes, ex_inv = load_excluded_index(a.exclude_evals)
    kept, dropped = [], Counter()
    seen_pairs = set()
    for r in rows:
        if r.get("passed_gate") is False:
            dropped["passed_gate_false"] += 1
            continue
        h = r.get("human_text") or ""
        m = r.get("mirror_text") or ""
        if not h or not m:
            dropped["empty_arm"] += 1
            continue
        if attack_reason(h):
            dropped["human_attack"] += 1
            continue
        hc = canonicalise(h, nfkc=not a.no_nfkc)
        mc = canonicalise(m, nfkc=not a.no_nfkc)
        # Check overlap on the CANONICALISED text, and on the mirror too. Checking the raw human text
        # missed any eval document that only matches after quote/dash/NFKC normalisation, which is the
        # form the eval files are stored in, and it never checked the mirror at all.
        if has_eval_overlap(hc, ex_hashes, ex_inv, thresh=0.40) or \
           has_eval_overlap(mc, ex_hashes, ex_inv, thresh=0.40):
            dropped["eval_overlap"] += 1
            continue
        if len(hc.split()) < a.min_words or len(mc.split()) < a.min_words:
            dropped["below_min_words"] += 1
            continue
        key = (norm_sha1(hc), r.get("procedure", "brief_expand"), r.get("write_model", ""))
        if key in seen_pairs:
            dropped["duplicate_pair"] += 1
            continue
        seen_pairs.add(key)
        out_r = dict(r)
        out_r["human_text"] = hc
        out_r["mirror_text"] = mc
        kept.append(out_r)

    print(f"kept {len(kept)} pairs, dropped {dict(dropped)}")
    if not kept:
        sys.exit(f"FATAL: 0 pairs kept after filtering; refusing to write {a.out}")

    pooled = audit([r["human_text"] for r in kept], [r["mirror_text"] for r in kept], f"{a.out} pooled")
    worst = pooled["worst_trivial_acc"]
    worst_src = "pooled"
    print(f"pooled max_trivial={pooled['max_trivial_acc']:.4f} worst_trivial={worst:.4f}")

    by_src = defaultdict(list)
    for r in kept:
        src = r.get("source") or (r.get("meta") or {}).get("source", "unknown")
        by_src[src].append(r)

    final = []
    for src, rs in sorted(by_src.items()):
        if len(rs) < a.drop_source_below:
            print(f"  DROP source {src}: {len(rs)} < {a.drop_source_below}")
            continue
        rep = audit([r["human_text"] for r in rs], [r["mirror_text"] for r in rs], f"source={src}")
        wacc = rep["worst_trivial_acc"]
        print(f"  {src:16s} n={len(rs):5d} worst={wacc:.4f} ({rep['gate']})")
        if wacc > worst:
            worst, worst_src = wacc, src
        final.extend(rs)

    # Validate leak gate BEFORE touching --out so a failing corpus is never left on disk.
    if worst >= 0.85:
        sys.exit(f"FATAL: leak gate failed: worst_trivial_acc={worst:.4f} at {worst_src} (>= 0.85)")
    if not final:
        sys.exit(f"FATAL: 0 pairs survived drop_source_below={a.drop_source_below}; refusing to write {a.out}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(final)} pairs -> {a.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--in", dest="inp", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--limit", type=int, default=2000)
    g.add_argument("--writers", default=DEFAULT_V5_WRITERS)
    g.add_argument("--brief-model", default="mistral/mistral-large-2512")
    g.add_argument("--procedures", default=",".join(PROCEDURES))
    g.add_argument("--seed", type=int, default=20261207)
    g.add_argument("--is-hard-neg", action="store_true")

    mp = sub.add_parser("mine-paired")
    mp.add_argument("--scores", required=True)
    mp.add_argument("--score-key", default="score", choices=["score", "ordinal_score", "ord_p_ai"],
                    help="score column in --scores rows used to rank hard negatives")
    mp.add_argument("--human-pool", required=True)
    mp.add_argument("--out", required=True)
    mp.add_argument("--exclude-evals", nargs="*", default=[])
    mp.add_argument("--top-k", type=int, default=1000)
    mp.add_argument("--min-words", type=int, default=60)
    mp.add_argument("--writers", default=DEFAULT_V5_WRITERS)
    mp.add_argument("--brief-model", default="mistral/mistral-large-2512")
    mp.add_argument("--procedures", default="brief_expand,rewrite,antislop")
    mp.add_argument("--seed", type=int, default=20261207)

    sp = sub.add_parser("splice")
    sp.add_argument("--pairs", required=True)
    sp.add_argument("--out", default="data/mixed_v5.jsonl")
    sp.add_argument("--eval-out", default="data/eval_mixed_v5.jsonl")
    sp.add_argument("--limit", type=int, default=2000)
    sp.add_argument("--eval-limit", type=int, default=300)
    sp.add_argument("--seed", type=int, default=17)

    fn = sub.add_parser("finalize")
    fn.add_argument("--src", nargs="+", required=True)
    fn.add_argument("--out", required=True)
    fn.add_argument("--exclude-evals", nargs="*", default=[])
    fn.add_argument("--min-words", type=int, default=60)
    fn.add_argument("--drop-source-below", type=int, default=30)
    fn.add_argument("--no-nfkc", action="store_true")

    a = ap.parse_args()
    return {
        "generate": cmd_generate,
        "mine-paired": cmd_mine_paired,
        "splice": cmd_splice,
        "finalize": cmd_finalize,
    }[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
