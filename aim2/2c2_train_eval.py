#!/usr/bin/env python3
"""
Sub-aim 2c, step 2: train a lightweight head on frozen wav2vec 2.0 hidden states.

    python 2c2_train_eval.py --train feats_train.pkl --val feats_val.pkl --test feats_test.pkl

Head: LayerNorm -> Conv1d(k=5) -> GELU -> Dropout -> Conv1d(k=1) over frames  

Reports per-feature precision, recall, F1 with speaker-level bootstrap CIs.
"""

import argparse, copy, pickle, random
from pathlib import Path
import numpy as np, pandas as pd
from aim2_common import bootstrap_prf, prf, pick_device


def runs_of_class(pred, min_frames):
    out, i, n = [], 0, len(pred)
    while i < n:
        j = i
        while j < n and pred[j] == pred[i]: j += 1
        if pred[i] != 0 and j - i >= min_frames: out.append((int(pred[i]), i, j))
        i = j
    return out


def overlaps(a0, a1, b0, b1):
    ov = min(a1, b1) - max(a0, b0)
    return ov > 0 and ov >= 0.5 * min(a1 - a0, b1 - b0)


def to_records(data, preds, types, min_frames):
    recs = []
    for d, p in zip(data, preds):
        pr = [(types[c - 1], a, b) for c, a, b in runs_of_class(p, min_frames)]
        gold = [(t, any(pt == t and overlaps(a, b, pa, pb) for pt, pa, pb in pr)) for t, a, b in d["spans"]]
        pred = [(pt, any(t == pt and overlaps(a, b, pa, pb) for t, a, b in d["spans"])) for pt, pa, pb in pr]
        recs.append(dict(speaker=d["speaker"], gold=gold, pred=pred))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--out-dir", default="aim2c_out"); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--cap", type=float, default=20.0); ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(exist_ok=True)
    import torch, torch.nn as nn
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    L = {k: pickle.load(open(getattr(a, k), "rb")) for k in ("train", "val", "test")}
    types = L["train"]["types"]; D = L["train"]["data"][0]["feats"].shape[1]; K = len(types) + 1
    for k, v in L.items():
        print(f"{k}: {len(v['data'])} sentences, {sum(len(d['spans']) for d in v['data'])} timed feature instances, "
              f"{len({d['speaker'] for d in v['data']})} speakers")
    dev = pick_device()
    class Head(nn.Module):
        def __init__(s):
            super().__init__(); s.ln = nn.LayerNorm(D); s.c1 = nn.Conv1d(D, a.hidden, 5, padding=2)
            s.act = nn.GELU(); s.dp = nn.Dropout(0.3); s.c2 = nn.Conv1d(a.hidden, K, 1)
        def forward(s, x):                       # x: (B, T, D)
            return s.c2(s.dp(s.act(s.c1(s.ln(x).transpose(1, 2))))).transpose(1, 2)   # (B, T, K)
    net = Head().to(dev)
    cnt = np.bincount(np.concatenate([d["labels"] for d in L["train"]["data"]]), minlength=K).astype(float)
    w = np.minimum(a.cap, cnt[0] / np.maximum(cnt, 1)); w[0] = 1.0
    print("frame class weights:", {k: round(float(v), 1) for k, v in zip(["none"] + types, w)})
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=dev), ignore_index=-100)

    def batchify(items):
        T = max(len(d["labels"]) for d in items)
        x = np.zeros((len(items), T, D), dtype=np.float32); y = np.full((len(items), T), -100)
        for i, d in enumerate(items):
            x[i, :len(d["labels"])] = d["feats"]; y[i, :len(d["labels"])] = d["labels"]
        return torch.tensor(x, device=dev), torch.tensor(y, device=dev)

    def predict(data):
        net.eval(); preds = []
        with torch.no_grad():
            for i in range(0, len(data), 32):
                items = data[i:i + 32]; x, _ = batchify(items); p = net(x).argmax(-1).cpu().numpy()
                preds += [p[j, :len(d["labels"])] for j, d in enumerate(items)]
        return preds

    def val_f1():
        v = prf(to_records(L["val"]["data"], predict(L["val"]["data"]), types, a.min_frames), types)["ALL"]["f1"]
        return -1.0 if np.isnan(v) else v

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2); best, state, log = -1, None, []
    tr = L["train"]["data"]
    for ep in range(1, a.epochs + 1):
        net.train(); random.shuffle(tr); tot = 0
        for i in range(0, len(tr), a.batch):
            x, y = batchify(tr[i:i + a.batch]); loss = lossf(net(x).reshape(-1, K), y.reshape(-1))
            loss.backward(); opt.step(); opt.zero_grad(); tot += loss.item()
        f = val_f1(); log.append(dict(epoch=ep, loss=tot, val_f1=f))
        if ep % 5 == 0 or ep == 1: print(f"epoch {ep}: loss {tot:.3f}  val instance F1 {f:.3f}")
        if f > best: best, state = f, copy.deepcopy(net.state_dict())
    net.load_state_dict(state); pd.DataFrame(log).to_csv(out / "val_log.csv", index=False)
    res = bootstrap_prf(to_records(L["test"]["data"], predict(L["test"]["data"]), types, a.min_frames), types, n_boot=a.boot, seed=a.seed)
    res.to_csv(out / "audio_test_results.csv", index=False); torch.save(state, out / "head.pt")
    print(f"\n== TEST (audio head, best val F1 {best:.3f}) ==")
    print(res[["feature", "n_gold", "n_pred", "precision", "recall", "f1", "f1_lo", "f1_hi"]].round(3).to_string(index=False))

main()
