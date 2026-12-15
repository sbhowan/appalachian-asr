#!/usr/bin/env python3
"""
Sub-aim 1c: matched same-speaker controls + GPBoost mixed-effects tree model.

    python 1c_model.py --labels word_labels.csv

1. For every feature word, sample same-speaker control words (not feature, not
   neighbor) nearest on word frequency, length and position in the utterance.
2. For each ASR system, fit a GPBoost model (gradient-boosted trees + random
   intercept for speaker) of word error on: feature, neighbor, frequency, length,
   position, speech rate and feature type.
3. Feature effect = mean change in predicted error probability when is_feature is
   switched 1 -> 0 on the feature words (counterfactual), with a speaker-level
   bootstrap CI (resample speakers, refit).

Requires: pip install gpboost pandas numpy
"""
import argparse
import numpy as np, pandas as pd, gpboost as gpb

COVS = ["zipf", "nchar", "relpos"]            # matching covariates (zipf = frequency)
PRED = ["is_feature", "is_neighbor", "zipf", "nchar", "relpos", "speech_rate"]


def sample_controls(W, k, caliper, seed):
    """W: one system's word rows. Returns set of (hit_id,pos) chosen as controls."""
    mu, sd = W[COVS].mean(), W[COVS].std().replace(0, 1)
    Z = ((W[COVS] - mu) / sd).values
    pool_idx = W.index[(W.is_feature == 0) & (W.is_neighbor == 0)]
    pool = W.loc[pool_idx].drop_duplicates(["clip_id", "word", "pos"])   # same sentence may recur
    by_spk = {s: g.index.values for s, g in pool.groupby("speaker_key")}
    chosen, used, miss = [], set(), 0
    feats = W[W.is_feature == 1].sample(frac=1, random_state=seed)
    for idx, fw in feats.iterrows():
        cand = [c for c in by_spk.get(fw.speaker_key, []) if c not in used]
        if not cand:
            miss += 1; continue
        d = np.sqrt(((Z[W.index.get_indexer(cand)] - Z[W.index.get_loc(idx)]) ** 2).sum(1))
        keep = [cand[j] for j in np.argsort(d)[:k] if d[j] <= caliper]
        if not keep:
            miss += 1; continue
        used.update(keep); chosen += keep
    print(f"   controls: {len(chosen)} chosen for {len(feats) - miss}/{len(feats)} feature words")
    return chosen


def spk_array(D):
    return D.speaker_key.astype(str).to_numpy(dtype=object) 


def design(D, ftypes):
    X = D[PRED].astype(float).copy()
    for f in ftypes:
        X["ft_" + f] = (D.feature_type == f).astype(float)
    return X


def fit(D, ftypes, rounds, seed):
    X, y = design(D, ftypes), D.error.values
    gp = gpb.GPModel(group_data=spk_array(D), likelihood="bernoulli_logit")
    params = dict(learning_rate=0.05, num_leaves=8, min_data_in_leaf=20, max_depth=4,
                  lambda_l2=1.0, verbose=-1, seed=seed)
    return gpb.train(params=params, train_set=gpb.Dataset(X, y), gp_model=gp, num_boost_round=rounds)


def feature_effect(bst, D, ftypes):
    """Counterfactual: predicted error probability on feature words with is_feature=1 vs 0."""
    F = D[D.is_feature == 1]
    X1, X0 = design(F, ftypes), design(F, ftypes)
    X0["is_feature"] = 0.0
    def p(X):
        out = bst.predict(data=X, group_data_pred=spk_array(F), pred_latent=True)
        return 1 / (1 + np.exp(-np.asarray(out["fixed_effect"])))   # population-level (no speaker offset)
    return float(np.mean(p(X1) - p(X0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="word_labels.csv")
    ap.add_argument("--controls", type=int, default=3, help="controls per feature word")
    ap.add_argument("--caliper", type=float, default=1.0, help="max standardized distance for a match")
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--boot", type=int, default=100, help="speaker bootstrap resamples (0 = skip)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    L = pd.read_csv(a.labels)
    ftypes = sorted(L.feature_type.unique())
    rng = np.random.default_rng(a.seed)
    results = []
    for system, W in L.groupby("system"):
        W = W.reset_index(drop=True)
        print(f"\n== {system} ==")
        ctrl = sample_controls(W, a.controls, a.caliper, a.seed)
        keep = W[(W.is_feature == 1) | (W.is_neighbor == 1)].index.union(ctrl)
        D = W.loc[keep].reset_index(drop=True)
        D["speech_rate"] = D.speech_rate.fillna(D.speech_rate.median())
        print(f"   {len(D)} rows, {D.speaker_key.nunique()} speakers; error rate: "
              f"feature {D[D.is_feature==1].error.mean():.3f}, "
              f"neighbor {D[D.is_neighbor==1].error.mean():.3f}, "
              f"control {D[(D.is_feature==0)&(D.is_neighbor==0)].error.mean():.3f}")
        bst = fit(D, ftypes, a.rounds, a.seed)
        est = feature_effect(bst, D, ftypes)
        imp = {n: int(v) for n, v in zip(bst.feature_name(), bst.feature_importance("gain"))}
        boots = []
        spk = D.speaker_key.unique()
        for b in range(a.boot):
            pick = rng.choice(spk, len(spk), replace=True)
            Db = pd.concat([D[D.speaker_key == s].assign(speaker_key=f"{s}#{j}") for j, s in enumerate(pick)])
            try:
                boots.append(feature_effect(fit(Db, ftypes, a.rounds, a.seed + b), Db, ftypes))
            except Exception:
                pass
        lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
        print(f"   FEATURE EFFECT: +{est:.3f} in P(error)  (95% bootstrap CI {lo:.3f} to {hi:.3f}, {len(boots)} resamples)")
        print(f"   split gain: {imp}")
        results.append(dict(system=system, effect=est, ci_low=lo, ci_high=hi,
                            n_rows=len(D), n_speakers=len(spk)))
        # per-feature-type effects (point estimates)
        for f in ftypes:
            sub = D[(D.feature_type == f)]
            if (sub.is_feature == 1).sum() >= 30:
                print(f"   {f}: {feature_effect(bst, sub, ftypes):+.3f}")
    pd.DataFrame(results).to_csv("feature_effects.csv", index=False)
    print("\nWrote feature_effects.csv")


main()
