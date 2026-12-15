#!/usr/bin/env python3
"""
Sub-aim 2a: train text taggers on gold transcripts.

    python 2a_train_taggers.py --train train_fw.csv --val val_fw.csv --test test_fw.csv

Inputs are CSVs with recovered feature_words (output of add_feature_words.py) and must be
speaker-disjoint splits. Tunes on val; scores test once at the end.
  CRF baseline : grid over c1, c2 (fast, CPU)
  RoBERTa      : roberta-base token classification, class-weighted cross-entropy,
                 best epoch chosen on val entity F1  (use --no-roberta to skip)

pip install sklearn-crfsuite joblib torch transformers pandas numpy wordfreq
"""

import argparse, copy, itertools, os, random
from pathlib import Path
import numpy as np, pandas as pd
from aim2_common import (load_sentences, CRFTagger, RobertaTagger, gold_records, prf, bootstrap_prf,
                         pick_device)


def val_f1(tagger, sents):
    v = prf(gold_records(tagger, sents), sorted({t for s in sents for t, _, _ in s["spans"]}))["ALL"]["f1"]
    return -1.0 if np.isnan(v) else v


def train_roberta(train, val, labels, a, log):
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = pick_device(); l2i = {l: i for i, l in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(a.model, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i).to(dev)

    # class weights: O = 1, others = min(cap, n_O / n_class)
    cnt = np.bincount([l2i[t] for s in train for t in s["tags"]], minlength=len(labels)).astype(float)
    w = np.minimum(a.cap, cnt[l2i["O"]] / np.maximum(cnt, 1)); w[l2i["O"]] = 1.0
    print("class weights:", {k: round(float(v), 1) for k, v in zip(labels, w)})
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=dev), ignore_index=-100)

    def encode(batch):
        enc = tok([s["tokens"] for s in batch], is_split_into_words=True, return_tensors="pt",
                  padding=True, truncation=True, max_length=256)
        y = torch.full(enc["input_ids"].shape, -100)
        for b, s in enumerate(batch):
            prev = None
            for k, wid in enumerate(enc.word_ids(b)):
                if wid is not None and wid != prev: y[b, k] = l2i[s["tags"][wid]]
                prev = wid
        return {k: v.to(dev) for k, v in enc.items()}, y.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best, best_state = -1, None
    for ep in range(1, a.epochs + 1):
        model.train(); random.shuffle(train); tot = 0
        for i in range(0, len(train), a.batch):
            x, y = encode(train[i:i + a.batch])
            loss = lossf(model(**x).logits.view(-1, len(labels)), y.view(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); tot += loss.item()
        f1 = val_f1(RobertaTagger(model=model, tok=tok), val)
        print(f"epoch {ep}: train loss {tot / max(1, len(train) / a.batch):.4f}  val entity F1 {f1:.3f}")
        log.append(dict(model="roberta", epoch=ep, val_f1=f1))
        if f1 > best:
            best, best_state = f1, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state); model.to(dev)
    out = Path(a.out_dir) / "roberta"; model.save_pretrained(out); tok.save_pretrained(out)
    return RobertaTagger(model=model, tok=tok), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--out-dir", default="models"); ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--cap", type=float, default=10.0)
    ap.add_argument("--boot", type=int, default=200); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-roberta", action="store_true")
    a = ap.parse_args(); Path(a.out_dir).mkdir(exist_ok=True)

    train, val, test = (load_sentences(p) for p in (a.train, a.val, a.test))
    types = sorted({t for s in train for t, _, _ in s["spans"]})
    labels = ["O"] + [f"{p}-{t}" for t in types for p in "BI"]
    for name, d in [("train", train), ("val", val), ("test", test)]:
        spk = {s["speaker"] for s in d}
        print(f"{name}: {len(d)} sentences, {len(spk)} speakers, {sum(len(s['spans']) for s in d)} feature spans")
    tr_spk, te_spk = {s["speaker"] for s in train}, {s["speaker"] for s in test}
    va_spk = {s["speaker"] for s in val}
    if tr_spk & te_spk or tr_spk & va_spk or va_spk & te_spk:
        print("WARNING: splits share speakers:", len((tr_spk & te_spk) | (tr_spk & va_spk) | (va_spk & te_spk)))

    log, finals = [], {}
    # --- CRF baseline: tune on val
    best = (-1, None)
    for c1, c2 in itertools.product([0.01, 0.1, 1.0], [0.01, 0.1, 1.0]):
        m = CRFTagger(c1, c2).fit(train); f = val_f1(m, val)
        log.append(dict(model="crf", c1=c1, c2=c2, val_f1=f)); print(f"CRF c1={c1} c2={c2}: val F1 {f:.3f}")
        if f > best[0]: best = (f, m)
    best[1].save(Path(a.out_dir) / "crf.joblib"); finals["crf"] = best[1]

    # --- RoBERTa
    if not a.no_roberta:
        finals["roberta"], _ = train_roberta(train, val, labels, a, log)

    # --- test: scored once per model
    for name, m in finals.items():
        res = bootstrap_prf(gold_records(m, test), types, n_boot=a.boot, seed=a.seed)
        res.insert(0, "model", name); res.to_csv(Path(a.out_dir) / f"test_results_{name}.csv", index=False)
        print(f"\n== TEST ({name}) ==\n" + res[["feature", "n_gold", "precision", "recall", "f1", "f1_lo", "f1_hi"]]
              .round(3).to_string(index=False))
    pd.DataFrame(log).to_csv(Path(a.out_dir) / "val_log.csv", index=False)

main()
