#!/usr/bin/env python3
"""
Sub-aim 1b: transcribe every clip with 3 ASR systems and label each gold word
correct (C), substituted (S) or deleted (D).

    python 1b_transcribe_and_score.py --csv speaker_output.csv --audio speaker_mp3s

Systems: wav2vec2 (fine-tuned CTC), whisper-small.

Each clip is transcribed once per system (even if several hits share it). 

Output: word_labels.csv (one row per gold word per system).
Requirements: pip install torch transformers librosa soundfile wordfreq pandas numpy
"""

import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from tqdm import tqdm
from wordfreq import zipf_frequency
from aim1_common import load_hits, flag_feature_words, fit_align, tokenize, TEXT_COL, FW_COL

MODELS = {"wav2vec2": "facebook/wav2vec2-large-960h-lv60-self",
          "whisper-small": "openai/whisper-small"}
SR = 16000


def make_asr(system):
    import torch
    from transformers import pipeline
    dev = 0 if torch.cuda.is_available() else -1
    kw = dict(model=MODELS[system], device=dev)
    if system.startswith("whisper"):
        kw["ignore_warning"] = True # Hides the chunk_length_s warning
        if dev == 0:
            kw["torch_dtype"] = torch.float16
    print(f"[{system}] loading {MODELS[system]} on device {dev}")
    return pipeline("automatic-speech-recognition", **kw)


def transcribe_all(system, clips, audio_dir, batch):
    cache = Path(f"hyp_{system}.jsonl")
    done = set()
    if cache.exists():
        done = {json.loads(l)["clip_file"] for l in open(cache, encoding="utf-8") if l.strip()}
    todo = [c for c in clips if c not in done]
    print(f"[{system}] {len(done)} cached, {len(todo)} to transcribe")
    if todo:
        import librosa
        asr = make_asr(system); t0 = time.time()
        if system == "wav2vec2":
            kw = dict(chunk_length_s=20, stride_length_s=(4, 4), batch_size=batch)
        else:
            kw = dict(chunk_length_s=30, batch_size=batch,
                      generate_kwargs={"language": "english", "task": "transcribe"})
        with open(cache, "a", encoding="utf-8") as f, open("transcribe_errors.log", "a") as log:
            for c in tqdm(todo, desc=system, unit="clip"):
                try:
                    y, _ = librosa.load(str(Path(audio_dir) / c), sr=SR, mono=True)
                    text = asr({"raw": y, "sampling_rate": SR}, **kw)["text"]
                    f.write(json.dumps(dict(clip_file=c, duration_s=round(len(y) / SR, 2), text=text)) + "\n")
                    f.flush()
                except Exception as e:
                    log.write(f"{system}\t{c}\t{type(e).__name__}: {e}\n"); log.flush()
    return {json.loads(l)["clip_file"]: json.loads(l) for l in open(cache, encoding="utf-8") if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="train.csv"); ap.add_argument("--audio", required=True)
    ap.add_argument("--systems", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--neighbors", type=int, default=2, help="words either side that count as neighbors")
    ap.add_argument("--out", default="word_labels_train.csv")
    a = ap.parse_args()

    hits = load_hits(a.csv).drop_duplicates(["feature_type", "clip_id", TEXT_COL, FW_COL]).reset_index(drop=True)
    clips = sorted(hits.clip_file.unique())
    print(f"{len(hits)} hits, {len(clips)} clips")

    hyps = {s: transcribe_all(s, clips, a.audio, 8) for s in a.systems}

    zc = {}
    rows = []
    for i, r in hits.iterrows():
        gold, flags, _ = flag_feature_words(r[TEXT_COL], r[FW_COL])
        if not len(gold) or not flags.any():
            continue
        fp = np.flatnonzero(flags); n = len(gold)
        for s in a.systems:
            h = hyps[s].get(r.clip_file)
            if h is None:
                continue
            ops, _ = fit_align(gold, tokenize(h["text"]))
            rate = len(tokenize(h["text"])) / h["duration_s"] if h["duration_s"] else np.nan
            for p, w in enumerate(gold):
                if w not in zc: zc[w] = zipf_frequency(w, "en")
                rows.append(dict(system=s, hit_id=i, feature_type=r.feature_type, speaker_key=r.speaker_key,
                    clip_id=r.clip_id, pos=p, word=w, is_feature=int(flags[p]),
                    is_neighbor=int((not flags[p]) and np.min(np.abs(fp - p)) <= a.neighbors),
                    label=ops[p], error=int(ops[p] != "C"), zipf=zc[w], nchar=len(w),
                    relpos=p / (n - 1) if n > 1 else .5, speech_rate=rate))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f"\nWrote {a.out}: {len(out)} rows")
    print("\nLabel counts by system and word type (%):")
    out["type"] = np.where(out.is_feature == 1, "feature", np.where(out.is_neighbor == 1, "neighbor", "other"))
    print((pd.crosstab([out.system, out.type], out.label, normalize="index") * 100).round(1).to_string())


main()
