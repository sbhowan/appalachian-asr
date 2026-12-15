#!/usr/bin/env python3
"""
Sub-aim 2b: run the trained tagger on ASR transcripts and measure what is lost.

    python 2b_test_on_asr.py --tagger models/roberta --test test_fw.csv \
    --hyp wav2vec2_greedy=hyp_wav2vec2.jsonl whisper_small=hyp_whisper-small.jsonl

--tagger : models/roberta (folder) or models/crf.joblib
--hyp    : one or more NAME=path pairs of transcript caches (hyp_*.jsonl from 1b / the LM script).
           The first one is the reference when comparing systems.

Outputs (in --out-dir):
  f1_lost.csv          F1 on gold text vs on each ASR transcript, per feature
  survival.csv         preserved / altered / deleted counts per feature and system, and how often
                       the tagger still found each
  transitions.csv      per-instance survival in the reference system vs. every other system
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from aim2_common import (load_sentences, load_tagger, gold_records, prf, spans_from_bio, align_map,
                         score_sentence, survival, tokenize)


def asr_records(tagger, sents, hyps):
    """Returns records (for P/R/F1) and instance rows (survival) for one ASR system."""
    todo, windows = [], []
    for s in sents:
        h = hyps.get(s["clip_file"])
        if h is None: windows.append(None); continue
        ht = tokenize(h["text"]); ops, match = align_map(s["tokens"], ht)
        got = [m for m in match if m is not None]
        j0, j1 = (min(got), max(got) + 1) if got else (0, 0)
        windows.append((ops, match, j0, ht[j0:j1]))
    preds = tagger.predict([w[3] if w else [] for w in windows])
    recs, inst = [], []
    for s, w, tags in zip(sents, windows, preds):
        if w is None: continue
        ops, match, j0, _ = w
        pspans = [(t, a + j0, b + j0) for t, a, b in spans_from_bio(tags)]
        g, p = score_sentence(s["spans"], pspans, match)
        recs.append(dict(speaker=s["speaker"], gold=[(t, r) for t, r, _ in g], pred=p, sid=(s["clip_id"], tuple(s["tokens"]))))
        for (t, a, b), (_, rec, k) in zip(s["spans"], g):
            inst.append(dict(sid=(s["clip_id"], tuple(s["tokens"])), idx=k, feature=t, speaker=s["speaker"],
                             status=survival(ops, a, b), found=bool(rec)))
    return recs, pd.DataFrame(inst)


def boot_loss(gold_recs, asr_recs, types, n_boot, seed):
    """Speaker bootstrap of F1(gold) - F1(asr), pairing the two record lists by sentence."""
    keep = {r["sid"] for r in asr_recs}; gold_recs = [r for r in gold_recs if r["sid"] in keep]
    rng = np.random.default_rng(seed); by_g, by_a = {}, {}
    for r in gold_recs: by_g.setdefault(r["speaker"], []).append(r)
    for r in asr_recs: by_a.setdefault(r["speaker"], []).append(r)
    spk = list(by_a); draws = {t: [] for t in types + ["ALL"]}
    for _ in range(n_boot):
        pick = rng.choice(len(spk), len(spk), replace=True)
        g = prf([r for i in pick for r in by_g.get(spk[i], [])], types)
        a = prf([r for i in pick for r in by_a[spk[i]]], types)
        for t in draws: draws[t].append((g[t]["f1"], a[t]["f1"], g[t]["f1"] - a[t]["f1"]))
    pg, pa = prf(gold_recs, types), prf(asr_recs, types); rows = []
    for t in draws:
        d = np.array(draws[t], dtype=float)
        lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
        rows.append(dict(feature=t, n_gold=pa[t]["n_gold"], f1_gold_text=pg[t]["f1"], f1_asr=pa[t]["f1"],
                         asr_precision=pa[t]["precision"], asr_recall=pa[t]["recall"],
                         f1_asr_lo=lo[1], f1_asr_hi=hi[1], f1_lost=pg[t]["f1"] - pa[t]["f1"],
                         lost_lo=lo[2], lost_hi=hi[2]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tagger", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--hyp", nargs="+", required=True); ap.add_argument("--out-dir", default="aim2b_out")
    ap.add_argument("--boot", type=int, default=200); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(exist_ok=True)

    sents = load_sentences(a.test); tagger = load_tagger(a.tagger)
    types = sorted({t for s in sents for t, _, _ in s["spans"]})
    gold_recs = [dict(r, sid=(s["clip_id"], tuple(s["tokens"]))) for r, s in zip(gold_records(tagger, sents), sents)]
    all_loss, all_surv, insts = [], [], {}
    for pair in a.hyp:
        name, path = pair.split("=", 1)
        hyps = {}
        for l in open(path, encoding="utf-8"):
            if l.strip(): r = json.loads(l); hyps[r["clip_file"]] = r
        recs, inst = asr_records(tagger, sents, hyps)
        print(f"[{name}] {len(recs)}/{len(sents)} test sentences have a transcript")
        loss = boot_loss(gold_recs, recs, types, a.boot, a.seed); loss.insert(0, "system", name); all_loss.append(loss)
        s = inst.groupby(["feature", "status"]).agg(n=("found", "size"), tagger_found=("found", "mean")).reset_index()
        s.insert(0, "system", name); all_surv.append(s); insts[name] = inst
    loss = pd.concat(all_loss); surv = pd.concat(all_surv)
    loss.to_csv(out / "f1_lost.csv", index=False); surv.to_csv(out / "survival.csv", index=False)

    ref = a.hyp[0].split("=")[0]; trans = []
    for name, inst in insts.items():
        if name == ref: continue
        m = insts[ref].merge(inst, on=["sid", "idx"], suffixes=("_ref", "_other"))
        t = m.groupby(["feature_ref", "status_ref", "status_other"]).size().rename("n").reset_index()
        t.insert(0, "compared_with", name); t.insert(0, "reference", ref); trans.append(t)
    if trans: pd.concat(trans).to_csv(out / "transitions.csv", index=False)

    print("\nF1 on gold text vs ASR (loss = gold - ASR; positive = F1 lost):")
    print(loss[["system", "feature", "n_gold", "f1_gold_text", "f1_asr", "f1_lost", "lost_lo", "lost_hi"]].round(3).to_string(index=False))
    print("\nSurvival of gold feature instances in the transcript:")
    print(surv.round(3).to_string(index=False))
    if trans: print("\nReference vs other system (rows = instance status in each):\n" + pd.concat(trans).to_string(index=False))

main()
