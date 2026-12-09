"""The feature model of Alderete & Sellami (2026) refitted on the 1,047 database nouns under the main coding
(D3, exploratory; Supplement S4): the morphological and prosodic features of the database repository with two
corrections, plus edge n-grams built on the cleaned stems (data.lrmp_features). Logistic regression (C = 1.0, L2,
lbfgs, max_iter 1000, balanced class weights). Ten-fold, 10 repetitions (seeds 42-51), on the same folds as
template match on the last vowel and the vocalized template. Macro-F1 and U (held-out cross-entropy against the
training prior).
Output: results/decisions/d3_benchmark.csv.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import decisions as M
from paths import RESULTS
from data import lrmp_features
from levels import keys
from dec_labels import load_all

R = str(RESULTS / 'decisions') + '/'


def three(T):
    return T.type_main.values.astype(str)


def main(reps=range(42, 52)):
    S, A, Z = load_all('main')
    X = lrmp_features(S)
    assert (X.index == S.index).all(), 'feature rows not aligned with nouns by recordID'
    tasks = {'a': S.a.values.astype(str), 'b': S.b.values.astype(str), '3-way': three(S)}
    K = {L: keys(S, L).values.astype(str) for L in ('last_vowel', 'vocalised')}
    rows = []
    for task, y in tasks.items():
        labs = sorted(set(y))
        for seed in reps:
            sp = M.core.splits(y, seed)
            pred = np.empty(len(y), dtype=object); ll = np.zeros(len(y)); lp = np.zeros(len(y))
            for tr, te in sp:
                m = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000, class_weight='balanced',
                                       random_state=42).fit(X.values[tr], y[tr])
                P = m.predict_proba(X.values[te]); cls = list(m.classes_)
                pred[te] = m.predict(X.values[te])
                ll[te] = -np.log2(np.clip(P[np.arange(len(te)), [cls.index(v) for v in y[te]]], 1e-12, 1))
                pri = pd.Series(y[tr]).value_counts(normalize=True)
                lp[te] = -np.log2(pri.reindex(y[te]).values)
            r = dict(task=task, seed=seed, LR_MP_f1=f1_score(y, pred, average='macro'), LR_MP_U=1 - ll.sum() / lp.sum())
            for L in K:
                r[L + '_f1'] = f1_score(y, M.core.cv_pred(K[L], y, sp), average='macro')
                hk, hp = M.core.cv_proba_xent(K[L], y, sp); r[L + '_U'] = 1 - hk / hp
            rows.append(r)
    D = pd.DataFrame(rows)
    D.round(4).to_csv(R + 'd3_benchmark.csv', index=False)
    return D.groupby('task').mean(numeric_only=True).drop(columns='seed')


if __name__ == '__main__':
    print(main().round(3).to_string())
