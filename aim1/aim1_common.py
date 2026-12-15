"""
Shared helpers for the Aim 1 pipeline.

Input CSV columns: recording, speaker, gold_transcript, feature_words, feature
  gold_transcript : the gold text of the hit sentence
  feature_words   : the feature word(s) inside that sentence
  feature         : the feature label (e.g. a-prefixing). If it has too many distinct
                    values to be a label, the file name is used instead.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd

REC_COL, SPK_COL, TEXT_COL = "recording", "speaker", "gold_transcript"
FW_COL, FEAT_COL = "feature_words", "feature"
SPEAKER_PREFIX_LEN = 5


def clip_parts(v):
    """'AOHP-SJ-1.117:' -> ('AOHP-SJ-1', '117', 'AOHP-SJ-1_117')"""
    clean = str(v).strip().rstrip(":")
    rec_id, num = clean.rsplit(".", 1)
    return rec_id, num, f"{rec_id}_{num}"


def load_hits(path):
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype=str, keep_default_na=False, sep=None, engine="python")
        df.columns = [c.strip() for c in df.columns]
        missing = {REC_COL, SPK_COL, TEXT_COL, FW_COL} - set(df.columns)
        if missing:
            raise SystemExit(f"{f.name}: missing columns {missing}; found {list(df.columns)}")
        if FEAT_COL in df.columns and df[FEAT_COL].nunique() <= 20:
            df["feature_type"] = df[FEAT_COL].str.strip()
        else:
            df["feature_type"] = f.stem
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    parts = df[REC_COL].map(clip_parts)
    df["rec_id"] = [p[0] for p in parts]
    df["clip_id"] = [p[2] for p in parts]
    df["clip_file"] = df["clip_id"] + ".mp3"
    df["subcorpus"] = df["rec_id"].str.split("-").str[0]
    df["speaker_key"] = df[REC_COL].str.strip().str[:SPEAKER_PREFIX_LEN] + "|" + df[SPK_COL].str.strip()
    return df


def normalize_text(s):
    """Lowercase, undo corpus markers, drop punctuation, split hyphens.
    CHECK against your data with 01_inspect_data.py."""
    s = str(s).lower()
    s = re.sub(r"@\s*@", "", s).replace("@", "")
    s = re.sub(r"\ba=\s*", "a-", s).replace("=", "")
    s = re.sub("[‘’]", "'", s)
    s = re.sub(r"[^a-z0-9'\-\s]", " ", s).replace("-", " ")
    return re.sub(r"\s+", " ", s).strip()


def tokenize(s):
    return normalize_text(s).split()


def _find_span(gold, sub):
    n, k = len(gold), len(sub)
    return [i for i in range(n - k + 1) if gold[i:i + k] == sub] if k else []


def flag_feature_words(gold_text, fw_text):
    """Return (gold_tokens, boolean flags, n_items_unmatched).
    Each item in feature_words (split on ; | , newline) is matched first as a
    contiguous phrase in the gold tokens, then, failing that, token by token.
    Text in [[double brackets]] inside gold_transcript is also treated as marked."""
    marked = re.findall(r"\[\[(.+?)\]\]", gold_text)
    gold = tokenize(re.sub(r"\[\[(.+?)\]\]", r"\1", gold_text))
    items = [x for x in re.split(r"[;|,\n]", fw_text) if x.strip()] + marked
    flags = np.zeros(len(gold), dtype=bool)
    unmatched = 0
    for it in items:
        sub = tokenize(it)
        spans = _find_span(gold, sub)
        if spans:
            for i in spans:
                flags[i:i + len(sub)] = True
            continue
        hit = False
        for t in sub:
            for i in _find_span(gold, [t]):
                flags[i] = True
                hit = True
        unmatched += 0 if hit else 1
    return gold, flags, unmatched


def fit_align(gold, hyp):
    """Word-level edit-distance alignment; ASR hypothesis may carry free extra
    words before/after the gold sentence (the clip is a longer span).
    Returns (ops, edits); ops[i] in 'C','S','D' for gold word i."""
    n, m = len(gold), len(hyp)
    if n == 0:
        return [], 0
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    idx = np.arange(m + 1, dtype=np.int32)
    h = np.array(hyp, dtype=object)
    for i in range(1, n + 1):
        tmp = np.empty(m + 1, dtype=np.int32)
        tmp[0] = D[i - 1, 0] + 1
        if m:
            sub = (h != gold[i - 1]).astype(np.int32)
            tmp[1:] = np.minimum(D[i - 1, :-1] + sub, D[i - 1, 1:] + 1)
        D[i] = np.minimum.accumulate(tmp - idx) + idx
    j = int(np.argmin(D[n]))
    edits = int(D[n, j])
    ops, i = [None] * n, n
    while i > 0:
        if j > 0 and D[i, j] == D[i - 1, j - 1] + (gold[i - 1] != hyp[j - 1]):
            ops[i - 1] = "C" if gold[i - 1] == hyp[j - 1] else "S"
            i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1:
            ops[i - 1] = "D"; i -= 1
        else:
            j -= 1
    return ops, edits
