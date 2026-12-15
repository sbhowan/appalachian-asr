# Does ASR Erase Appalachian Grammar?

Final project testing whether speech recognition (wav2vec 2.0 and Whisper small) mistranscribes
Appalachian English grammar (a-prefixing, negative concord, personal datives, done-perfect), and
whether those features can still be detected after ASR. 

Data: [the Audio-Aligned and Parsed Corpus of Appalachian English (AAPCAppE)](https://www.aapcappe.org).

**Aim 1: Error attribution.** Compares word error on feature words with matched same-speaker
control words, using a GPBoost mixed-effects model.

**Aim 2: Detection.** Trains CRF and RoBERTa taggers on gold text, tests them on ASR transcripts,
and trains a detector on frozen wav2vec 2.0 hidden states.

## Pipeline (run in this order)

| Step | Script |
| --- | --- |
| Transcribe and score words | `1b_transcribe_and_score.py` |
| Fit the feature-effect model | `1c_model.py` |
| Make speaker-disjoint splits | `make_splits.py` |
| Train text taggers (CRF, RoBERTa) | `2a_train_taggers.py` |
| Test taggers on ASR transcripts | `2b_test_on_asr.py` |
| Extract audio features and train the detector | `2c1_extract.py`, `2c2_train_eval.py` |

Shared helpers are in `aim1_common.py` and `aim2_common.py`.

## Setup

```
pip install -r requirements.txt
brew install libomp
```

The corpus audio and CSVs are not included.
