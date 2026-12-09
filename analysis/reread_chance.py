"""Raw and corrected Macro-F1 for External against the rest on the exploration set (732 nouns, database labels, one
ten-fold division; Supplement S1). Exploratory.
Each score is corrected by subtracting the level's mean score with the labels permuted 100 times (folds rebuilt for
each permutation). Differences between levels: paired bootstrap over nouns (2,000 resamples) of the raw difference,
shifted by the difference of the two chance means. Seed 20261208.
Output: results/reread_chance_posthoc.json.
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
from data import load_nouns, folds
from levels import keys
from models import TemplateMatch
from tasks import task
from paths import RESULTS

OUT = RESULTS / 'reread_chance_posthoc.json'
NP, NPT, B, SEED = 100, 200, 2000, 20261208


def mf1(y, p):
    return f1_score(y, p, average='macro', zero_division=0)


def oof_pred(k, yv):
    pred = np.empty(len(yv), dtype=object)
    for tr, te in folds(pd.Series(yv)):
        m = TemplateMatch(fallback='global', tie='global').fit(list(k[tr]), list(yv[tr]))
        pred[te] = m.predict(list(k[te]))[0]
    return pred


def cv_block(sub, y, levels, rng):
    """Out-of-fold predictions, raw score and chance mean for each level on one task."""
    yv = np.asarray(y.values, dtype=object); out = {}
    perms = [rng.permutation(yv) for _ in range(NP)]
    for lv in levels:
        k = np.asarray(keys(sub, lv).values, dtype=object)
        pred = oof_pred(k, yv)
        ch = np.array([mf1(yp, oof_pred(k, yp)) for yp in perms])
        out[lv] = dict(y=yv, pred=pred, raw=mf1(yv, pred), chance=float(ch.mean()), chance_sd=float(ch.std()),
                       n_keys=int(len(set(k))))
    return out


def boot_diff(blk, a, b, idx):
    da, db = blk[a], blk[b]
    raw = np.array([mf1(da['y'][i], da['pred'][i]) - mf1(db['y'][i], db['pred'][i]) for i in idx])
    shift = da['chance'] - db['chance']
    return raw - shift


def summ(blk):
    return {lv: dict(n_keys=d['n_keys'], raw=round(d['raw'], 3), chance=round(d['chance'], 3),
                     corrected=round(d['raw'] - d['chance'], 3)) for lv, d in blk.items()}


def diffs(blk, pairs, rng):
    n = len(next(iter(blk.values()))['y']); idx = [rng.integers(0, n, n) for _ in range(B)]
    res, bs = {}, {}
    for a, b in pairs:
        d = boot_diff(blk, a, b, idx); bs[(a, b)] = d
        obs = (blk[a]['raw'] - blk[a]['chance']) - (blk[b]['raw'] - blk[b]['chance'])
        res[f'{a} - {b}'] = dict(corrected=round(obs, 3), ci95=[round(x, 3) for x in np.percentile(d, [2.5, 97.5])],
                                 raw=round(blk[a]['raw'] - blk[b]['raw'], 3))
    return res, bs


def main():
    rng = np.random.default_rng(SEED); R = {}
    S = load_nouns(); E, H = S[S.split_A == 'explore'], S[S.split_A == 'holdout']
    ALL8 = ['consonant_count', 'derivation', 'foot', 'abstract_cv', 'lh', 'last_vowel', 'melody', 'vocalised']

    # External against the rest, exploration set, database labels, one ten-fold division
    sub, y = task(E, 'External'); blk = cv_block(sub, y, ALL8, rng)
    d, _ = diffs(blk, [('vocalised', 'abstract_cv'), ('vocalised', 'last_vowel'), ('melody', 'last_vowel'),
                       ('last_vowel', 'abstract_cv'), ('vocalised', 'melody')], rng)
    R['External, exploration set'] = dict(n=len(sub), levels=summ(blk), differences=d)

    json.dump(R, open(OUT, 'w'), indent=1)
    return R


if __name__ == '__main__':
    print(json.dumps(main(), indent=1))
