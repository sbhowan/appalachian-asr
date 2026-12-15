#!/usr/bin/env python3
"""
Sub-aim 2c, step 1: extract frozen wav2vec 2.0 hidden states and frame labels.

    python 2c1_extract.py --csv train_fw.csv --audio speaker_mp3s --out feats_train.pkl
    python 2c1_extract.py --csv val_fw.csv --audio speaker_mp3s --out feats_val.pkl
    python 2c1_extract.py --csv test_fw.csv --audio speaker_mp3s --out feats_test.pkl

For each gold sentence: the clip is run through the fine-tuned CTC model, which gives 
(a) hidden states and (b) greedy word timestamps. Gold words are aligned to the model's 
own words, so each gold feature instance gets a time span.

Feature words that were deleted by the model have no time span and are skipped.
"""

import argparse, pickle
from pathlib import Path
import numpy as np
from aim2_common import load_sentences, align_map, pick_device

SR, FRAME = 16000, 320   # 20 ms per frame


def ctc_words(ids, pad_id, delim_id, id2tok):
    """Greedy CTC ids per frame -> [(word, start_frame, end_frame_exclusive)]."""
    words, cur, start, last, prev = [], [], None, None, None
    for t, i in enumerate(ids):
        if i != prev and i != pad_id:
            if i == delim_id:
                if cur: words.append(("".join(cur), start, last + 1)); cur, start = [], None
            else:
                if not cur: start = t
                cur.append(id2tok[i])
        if i != pad_id and i != delim_id: last = t
        prev = i
    if cur: words.append(("".join(cur), start, last + 1))
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--audio", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/wav2vec2-large-960h-lv60-self")
    ap.add_argument("--layers", nargs="+", type=int, default=[12, 18])
    ap.add_argument("--pad", type=int, default=25, help="frames of context around the sentence")
    ap.add_argument("--min-correct", type=float, default=0.5)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import torch, librosa
    from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
    from tqdm import tqdm
    dev = pick_device(); proc = Wav2Vec2Processor.from_pretrained(a.model)
    model = Wav2Vec2ForCTC.from_pretrained(a.model).to(dev).eval()
    vocab = proc.tokenizer.get_vocab(); id2tok = {i: t for t, i in vocab.items()}
    pad_id, delim_id = vocab["<pad>"], vocab["|"]
    types = None; sents = load_sentences(a.csv)[: a.limit]
    types = sorted({t for s in sents for t, _, _ in s["spans"]}); t2i = {t: i + 1 for i, t in enumerate(types)}
    by_clip = {}
    for s in sents: by_clip.setdefault(s["clip_file"], []).append(s)
    data, stats = [], dict(sentences=0, kept=0, instances=0, instances_timed=0)
    for clip, group in tqdm(by_clip.items(), desc="clips"):
        y, _ = librosa.load(str(Path(a.audio) / clip), sr=SR, mono=True); H, ids = [], []
        for st in range(0, len(y), SR * 30):
            x = proc(y[st:st + SR * 30], sampling_rate=SR, return_tensors="pt").input_values.to(dev)
            with torch.no_grad(): o = model(x, output_hidden_states=True)
            H.append(torch.cat([o.hidden_states[l][0] for l in a.layers], -1).half().cpu().numpy())
            ids += o.logits[0].argmax(-1).cpu().tolist()
        H = np.concatenate(H); words = ctc_words(ids, pad_id, delim_id, id2tok)
        hyp = [w[0].lower() for w in words]
        for s in group:
            stats["sentences"] += 1; stats["instances"] += len(s["spans"])
            ops, match = align_map(s["tokens"], hyp)
            if not ops or ops.count("C") / len(ops) < a.min_correct: continue
            got = [m for m in match if m is not None]
            f0 = max(0, words[min(got)][1] - a.pad); f1 = min(len(H), words[max(got)][2] + a.pad)
            lab = np.zeros(f1 - f0, dtype=np.int64); spans = []
            for t, ga, gb in s["spans"]:
                ms = [match[i] for i in range(ga, gb) if match[i] is not None]
                if not ms: continue
                a0, b0 = words[min(ms)][1], words[max(ms)][2]
                lab[max(0, a0 - f0):max(0, b0 - f0)] = t2i[t]; spans.append((t, a0 - f0, b0 - f0))
            stats["kept"] += 1; stats["instances_timed"] += len(spans)
            data.append(dict(speaker=s["speaker"], sid=(s["clip_id"], tuple(s["tokens"])), feats=H[f0:f1], labels=lab,
                             spans=spans, n_spans_total=len(s["spans"])))
    pickle.dump(dict(data=data, types=types, layers=a.layers), open(a.out, "wb"))
    print(stats, "->", a.out)

main()
