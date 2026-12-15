"""
Shared code for Aim 2: BIO tags, ASR alignment with word mapping, span scoring.
Uses aim1_common.py (CSV loading, text normalization, feature-word flagging).
"""

import numpy as np
import pandas as pd
from aim1_common import load_hits, flag_feature_words, tokenize, TEXT_COL, FW_COL


# ---------------------------------------------------------------- BIO data
def runs(flags):
    """Contiguous runs of True -> [(start, end_exclusive)]."""
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]: j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def load_sentences(csv_path):
    """One record per unique gold sentence with BIO tags for every feature type
    found in it. Rows with no located feature word still give an all-O sentence."""
    hits = load_hits(csv_path)
    sents = {}
    for _, r in hits.iterrows():
        gold, flags, _ = flag_feature_words(r[TEXT_COL], r[FW_COL])
        if not gold:
            continue
        key = (r.clip_id, tuple(gold))
        s = sents.setdefault(key, dict(clip_id=r.clip_id, clip_file=r.clip_file, speaker=r.speaker_key,
                                       tokens=list(gold), tags=["O"] * len(gold), spans=[]))
        for a, b in runs(flags):
            if all(t == "O" for t in s["tags"][a:b]):
                s["tags"][a:b] = [f"B-{r.feature_type}"] + [f"I-{r.feature_type}"] * (b - a - 1)
                s["spans"].append((r.feature_type, a, b))
    return list(sents.values())


def spans_from_bio(tags):
    """BIO tags -> [(type, start, end_exclusive)]; an I- tag without B- starts a span."""
    out, cur = [], None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and (cur is None or cur[0] != t[2:])):
            if cur: out.append((cur[0], cur[1], i)); cur = None
            if t != "O": cur = (t[2:], i)
    return out


# ------------------------------------------------------- alignment with mapping
def align_map(gold, hyp):
    """Edit-distance alignment; the hypothesis may have free extra words at both ends.
    Returns ops ('C','S','D' per gold word) and match[i] = index of the aligned hyp word
    (None for deleted words)."""
    n, m = len(gold), len(hyp)
    if n == 0: return [], []
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    idx = np.arange(m + 1, dtype=np.int32)
    h = np.array(hyp, dtype=object)
    for i in range(1, n + 1):
        tmp = np.empty(m + 1, dtype=np.int32); tmp[0] = D[i - 1, 0] + 1
        if m:
            tmp[1:] = np.minimum(D[i - 1, :-1] + (h != gold[i - 1]).astype(np.int32), D[i - 1, 1:] + 1)
        D[i] = np.minimum.accumulate(tmp - idx) + idx
    j = int(np.argmin(D[n])); ops, match, i = [None] * n, [None] * n, n
    while i > 0:
        if j > 0 and D[i, j] == D[i - 1, j - 1] + (gold[i - 1] != hyp[j - 1]):
            ops[i - 1] = "C" if gold[i - 1] == hyp[j - 1] else "S"; match[i - 1] = j - 1; i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1:
            ops[i - 1] = "D"; i -= 1
        else:
            j -= 1
    return ops, match


def survival(ops, a, b):
    o = ops[a:b]
    return "preserved" if all(x == "C" for x in o) else ("deleted" if all(x == "D" for x in o) else "altered")


# ---------------------------------------------------------------- scoring
def score_sentence(spans_gold, spans_pred, match):
    """Compare predicted spans (in hypothesis coordinates) with gold spans.
    match[i] = hypothesis index of gold word i (identity for gold text).
    A gold instance is recalled if a same-type predicted span overlaps any of its
    aligned hypothesis words; a predicted span is correct if it overlaps a same-type
    gold instance. Returns per-instance rows and per-prediction rows."""
    gold_rows, pred_rows = [], []
    gold_h = [(t, {match[i] for i in range(a, b) if match[i] is not None}) for t, a, b in spans_gold]
    for k, (t, hs) in enumerate(gold_h):
        rec = any(pt == t and hs & set(range(pa, pb)) for pt, pa, pb in spans_pred)
        gold_rows.append((t, rec, k))
    for pt, pa, pb in spans_pred:
        ok = any(t == pt and hs & set(range(pa, pb)) for t, hs in gold_h)
        pred_rows.append((pt, ok))
    return gold_rows, pred_rows


def prf(records, types):
    """records: list of dicts {speaker, gold:[(type, recalled)], pred:[(type, correct)]}."""
    out = {}
    for t in list(types) + ["ALL"]:
        g = sum(1 for r in records for ty, _ in r["gold"] if t in (ty, "ALL"))
        rc = sum(1 for r in records for ty, x in r["gold"] if t in (ty, "ALL") and x)
        p = sum(1 for r in records for ty, _ in r["pred"] if t in (ty, "ALL"))
        c = sum(1 for r in records for ty, x in r["pred"] if t in (ty, "ALL") and x)
        P = c / p if p else np.nan; R = rc / g if g else np.nan
        F = 2 * P * R / (P + R) if (p and g and P + R > 0) else np.nan
        out[t] = dict(n_gold=g, n_pred=p, precision=P, recall=R, f1=F)
    return out


def bootstrap_prf(records, types, n_boot=200, seed=0):
    """Speaker-level bootstrap: resample speakers with replacement."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in records: by.setdefault(r["speaker"], []).append(r)
    spk = list(by); point = prf(records, types); draws = {t: [] for t in point}
    for _ in range(n_boot):
        pick = rng.choice(len(spk), len(spk), replace=True)
        b = [r for i in pick for r in by[spk[i]]]
        for t, v in prf(b, types).items(): draws[t].append((v["precision"], v["recall"], v["f1"]))
    rows = []
    for t, v in point.items():
        d = np.array(draws[t], dtype=float)
        lo = np.nanpercentile(d, 2.5, axis=0) if len(d) else [np.nan] * 3
        hi = np.nanpercentile(d, 97.5, axis=0) if len(d) else [np.nan] * 3
        rows.append(dict(feature=t, n_gold=v["n_gold"], n_pred=v["n_pred"],
            precision=v["precision"], p_lo=lo[0], p_hi=hi[0], recall=v["recall"], r_lo=lo[1], r_hi=hi[1],
            f1=v["f1"], f1_lo=lo[2], f1_hi=hi[2]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- taggers
def crf_features(toks, i):
    w = toks[i]
    f = {"w": w, "suf2": w[-2:], "suf3": w[-3:], "pre2": w[:2], "len": min(len(w), 8),
         "is_a": w == "a", "ing": w.endswith("ing") or w.endswith("in'"), "nt": w.endswith("n't"),
         "neg": w in {"not", "never", "no", "nobody", "nothing", "none", "nowhere", "neither", "nor", "nary"},
         "obj": w in {"me", "him", "her", "us", "them", "em"}, "done": w == "done"}
    for k in (-2, -1, 1, 2):
        j = i + k
        f[f"w{k}"] = toks[j] if 0 <= j < len(toks) else ("<s>" if j < 0 else "</s>")
    f["BOS"] = i == 0; f["EOS"] = i == len(toks) - 1
    return f


class CRFTagger:
    def __init__(self, c1=0.1, c2=0.1):
        self.c1, self.c2, self.crf = c1, c2, None

    def fit(self, sents):
        import sklearn_crfsuite
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=self.c1, c2=self.c2, max_iterations=200,
                                        all_possible_transitions=True)
        self.crf.fit([[crf_features(s["tokens"], i) for i in range(len(s["tokens"]))] for s in sents],
                     [s["tags"] for s in sents])
        return self

    def predict(self, token_lists):
        return self.crf.predict([[crf_features(t, i) for i in range(len(t))] for t in token_lists]) if token_lists else []

    def save(self, path):
        import joblib; joblib.dump(self, path)

    @staticmethod
    def load(path):
        import joblib; return joblib.load(path)


def pick_device():
    import torch
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"


class RobertaTagger:
    """Wraps a saved Hugging Face token-classification model directory."""
    def __init__(self, path=None, model=None, tok=None):
        from transformers import AutoTokenizer, AutoModelForTokenClassification
        if path is not None:
            tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
            model = AutoModelForTokenClassification.from_pretrained(path).to(pick_device())
        self.tok, self.model = tok, model
        self.dev = next(model.parameters()).device; self.id2label = model.config.id2label

    def predict(self, token_lists, batch=32):
        import torch
        out = []; was_training = self.model.training; self.model.eval()
        for s in range(0, len(token_lists), batch):
            chunk = [t if t else ["."] for t in token_lists[s:s + batch]]
            enc = self.tok(chunk, is_split_into_words=True, return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                pred = self.model(**{k: v.to(self.dev) for k, v in enc.items()}).logits.argmax(-1).cpu().numpy()
            for b, toks in enumerate(chunk):
                wid, tags, seen = enc.word_ids(b), ["O"] * len(toks), set()
                for k, w in enumerate(wid):
                    if w is not None and w not in seen:
                        seen.add(w); tags[w] = self.id2label[int(pred[b, k])]
                out.append(tags)
        if was_training: self.model.train()
        return [o if tl else [] for o, tl in zip(out, token_lists)]


def load_tagger(path):
    return CRFTagger.load(path) if str(path).endswith(".joblib") else RobertaTagger(path)


def gold_records(tagger, sents):
    """Run a tagger on gold tokens and score it (identity word mapping)."""
    preds = tagger.predict([s["tokens"] for s in sents])
    recs = []
    for s, tags in zip(sents, preds):
        g, p = score_sentence(s["spans"], spans_from_bio(tags), list(range(len(s["tokens"]))))
        recs.append(dict(speaker=s["speaker"], gold=[(t, r) for t, r, _ in g], pred=p))
    return recs
