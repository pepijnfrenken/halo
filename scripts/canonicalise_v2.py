#!/usr/bin/env python3
"""One canonicalisation transform, shared by training, mining and eval.

WHY THIS EXISTS
    `collapse_eval.py` only ran ``" ".join(t.split())``. That removes newlines and nothing else, so the
    "collapsed" eval files still carried 56.1% curly quotes and 28.6% em/en-dashes where `pairs_v3` has
    0.0%, 100% ``<p>`` HTML on the 2,000 Stack Exchange rows, and 80 zero-width-space rows on RAID. Any
    human-FPR number computed on those files mixes three artefacts with the thing it claims to measure.

    This module applies the full transform: strip HTML tags, strip inline markdown, drop invisible
    Unicode, ASCII-normalise quotes and dashes, then collapse all whitespace runs to one space. The same
    function must be applied to training text, to mined negatives and to eval text, or the numbers are
    not comparable by construction.

USAGE
    python scripts/canonicalise_v2.py data/human_heldout_full.jsonl data/human_v2_canon.jsonl
    python scripts/canonicalise_v2.py in.jsonl out.jsonl --keep-html   # for the falsification arm
"""
import argparse
import html
import json
import re
import sys
import unicodedata

# HTML: only real tag names, anchored on a name character after optional `/`.
# The previous TAG regex was `<[^>]{1,200}>`, which is catastrophic on ordinary prose: "if a < b and c > d"
# became "if a d", and "the value < 5 and > 2 is fine" became "the value 2 is fine". Every canonicalised
# document was being silently mutilated. A tag must open with an ASCII letter or `/` immediately followed
# by one, so `<` used as a comparison can never match.
TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]{0,14}(\s[^<>]{0,300})?/?>")
BLOCK = re.compile(r"</?(p|br|div|li|ul|ol|h[1-6]|blockquote|pre|code|table|tr|td|th)\b[^<>]{0,300}>", re.I)
# Inline markdown that differs systematically between our human and mirror arms.
MD_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\n([\s\S]{1,5000}?)```")
MD_STRONG = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
MD_ITALIC = re.compile(r"(?<![A-Za-z0-9_\\])([*_])(?=\S)([^*\n_]+?)(?<=\S)\1(?![A-Za-z0-9_])")
MD_HEAD = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
MD_QUOTE = re.compile(r"^\s{0,3}>\s?", re.M)
MD_HR = re.compile(r"^\s{0,3}(?:[-*_]\s*){3,}$", re.M)
MD_BULLET = re.compile(r"^\s{0,3}[-*+]\s+", re.M)
MD_LINK = re.compile(r"\[([^\]]{1,200})\]\([^)]{1,300}\)")
MD_CODE = re.compile(r"`{1,3}([^`]{1,5000})`{1,3}")
# Invisible / zero-width characters. RAID attack rows insert U+200B between every character.
INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
# Typographic punctuation normalised to ASCII so a detector cannot key on it.
QUOTES = {0x2018: "'", 0x2019: "'", 0x201a: "'", 0x201b: "'", 0x201c: '"', 0x201d: '"',
          0x201e: '"', 0x201f: '"', 0x2032: "'", 0x2033: '"', 0x00ab: '"', 0x00bb: '"'}
DASHES = {0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: "-", 0x2015: "-",
          0x2212: "-", 0x2026: "...", 0x00a0: " "}
WS = re.compile(r"\s+")
# Spaced hyphen as a rewrite artefact. Found by the reviewer on 2026-12-06: in pairs_v3 wikipedia,
# " - " appears in 42.8% of AI mirrors against 6.9% of human originals, so it is a mirror-pipeline tell that
# a detector can key on. Collapsing it to a comma-free hyphen keeps the words and drops the artefact.
SPACED_HYPHEN = re.compile(r"\s+-\s+")


def canonicalise(text, strip_html=True, strip_markdown=True, nfkc=False):
    t = text or ""
    t = INVISIBLE.sub("", t)
    if strip_html:
        # Unescape FIRST, then strip tags. Escaped markup (&lt;div&gt;) only becomes a tag after
        # unescaping, so the reverse order leaves 390/2,460 Stack Exchange rows still carrying tags, with
        # the most common survivors being </div>, <br> and </p>. Strip invisible chars again after
        # unescaping so numeric entities (&#8203;, &zwnj;, &shy;) cannot survive HTML decoding.
        t = html.unescape(t)
        t = INVISIBLE.sub("", t)
        t = BLOCK.sub(" ", t)      # block tags become a space so words do not fuse
        t = TAG.sub("", t)
        t = html.unescape(t)       # a second pass for double-escaped input, cheap and idempotent
        t = INVISIBLE.sub("", t)
    if nfkc:
        t = unicodedata.normalize("NFKC", t)
        t = INVISIBLE.sub("", t)
    if strip_markdown:
        t = MD_FENCE.sub(r" \1 ", t)
        t = MD_CODE.sub(r"\1", t)
        t = MD_LINK.sub(r"\1", t)
        t = MD_STRONG.sub(r"\2", t)
        t = MD_ITALIC.sub(r"\2", t)
        t = MD_HR.sub(" ", t)
        t = MD_QUOTE.sub("", t)
        t = MD_HEAD.sub("", t)
        t = MD_BULLET.sub("", t)
    t = t.translate(QUOTES).translate(DASHES)
    # " - " -> ", " keeps the two words separate (a hyphen would fuse them into one token) and removes
    # the pipeline tell from both arms identically. Guard the two degenerate cases it creates: a hyphen
    # already adjacent to a comma, and a hyphen at a clause boundary where a comma already sits.
    t = re.sub(r",\s*-\s*", ", ", t)
    t = SPACED_HYPHEN.sub(", ", t)
    t = re.sub(r",\s*,", ",", t)
    t = WS.sub(" ", t).strip()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep-html", action="store_true", help="do NOT strip HTML (falsification arm)")
    ap.add_argument("--keep-markdown", action="store_true")
    ap.add_argument("--nfkc", action="store_true",
                    help="apply Unicode NFKC normalisation before punctuation folding")
    ap.add_argument("--pairs", action="store_true",
                    help="treat input as a pair file: transform human_text and mirror_text, not text. "
                         "Without this, running the CLI on pairs_v3 silently leaves both arms untouched, "
                         "which is the failure mode where a build 'succeeds' and changes nothing.")
    a = ap.parse_args()

    n = changed = 0
    with open(a.src, errors="replace") as fi, open(a.dst, "w") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if a.pairs:
                fields = ("human_text", "mirror_text")
            else:
                if "text" not in r and "human_text" in r:
                    sys.exit(f"FATAL: {a.src} is a pair file. Pass --pairs, or every row would pass "
                             f"through unchanged and the build would look successful while doing nothing.")
                fields = ("text",)
            for f in fields:
                t = r.get(f, "")
                c = canonicalise(t, strip_html=not a.keep_html,
                                 strip_markdown=not a.keep_markdown, nfkc=a.nfkc)
                if c != t:
                    changed += 1
                r[f] = c
            if "label" not in r and not a.pairs:
                r["label"] = 0
            fo.write(json.dumps(r) + "\n")
            n += 1
    if n == 0:
        sys.exit(f"FATAL: {a.src} yielded zero rows")
    print(f"{a.src} -> {a.dst}: {n} rows, {changed} changed "
          f"(html={'kept' if a.keep_html else 'stripped'}, md={'kept' if a.keep_markdown else 'stripped'})")


if __name__ == "__main__":
    main()
