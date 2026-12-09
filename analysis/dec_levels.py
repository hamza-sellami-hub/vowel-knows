"""Comparison of levels for each decision on the database (D2, exploratory; Sections 5.4 and 6.1), with the rules of
the specified comparison: 100 ten-fold divisions stratified by the decision label (seeds 1000-1099), template match,
Macro-F1 minus the level's chance value (mean Macro-F1 with permuted labels, 100 permutations), stable winner among
the five levels of Nirheche (2026) if first in at least 95 divisions; accuracy, kappa and U (held-out cross-entropy).
Output: results/decisions/d2_levels.csv.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, cohen_kappa_score, accuracy_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import decisions as M
from paths import RESULTS
from levels import keys
from dec_labels import load_all

R = str(RESULTS / 'decisions') + '/'
ORIG = ['consonant_count', 'abstract_cv', 'vocalised', 'melody', 'last_vowel']
LV = ORIG + ['edge2', 'edge3', 'edge4']
TASKS = [('a', None), ('b', None), ('b_prime', None), ('b_prime_iu', M.iu), ('rev', None)]


def run_task(S, dec, sub, seeds=range(1000, 1100), nperm=100):
    col = 'b_prime' if dec == 'b_prime_iu' else dec
    T = S[S[col].notna()]
    if sub is not None:
        T = T[sub(T)]
    y = T[col].values.astype(str); K = {L: keys(T, L).values.astype(str) for L in LV}
    rows = []
    for s in seeds:
        sp = M.core.splits(y, s)
        r = dict(seed=s)
        for L in LV:
            p = M.core.cv_pred(K[L], y, sp)
            r[L] = f1_score(y, p, average='macro'); r[L + '_acc'] = accuracy_score(y, p); r[L + '_kappa'] = cohen_kappa_score(y, p)
            hk, hp = M.core.cv_proba_xent(K[L], y, sp); r[L + '_U'] = 1 - hk / hp
        rows.append(r)
    D = pd.DataFrame(rows)
    rng = np.random.default_rng(5000)
    ch = {L: [] for L in LV}
    for i in range(nperm):
        yp = rng.permutation(y); sp = M.core.splits(yp, 1000 + i)
        for L in LV:
            ch[L].append(f1_score(yp, M.core.cv_pred(K[L], yp, sp), average='macro'))
    chance = {L: float(np.mean(v)) for L, v in ch.items()}
    corr = pd.DataFrame({L: D[L] - chance[L] for L in LV})
    wins = corr[ORIG].idxmax(axis=1).value_counts().to_dict()
    out = []
    for L in LV:
        out.append(dict(task=dec, n=len(T), level=L, macro_f1=D[L].mean(), chance=chance[L], corrected=corr[L].mean(),
                        corrected_min=corr[L].min(), accuracy=D[L + '_acc'].mean(), kappa=D[L + '_kappa'].mean(),
                        U=D[L + '_U'].mean(), first_among_original=int(wins.get(L, 0)) if L in ORIG else None))
    return out


def main():
    S, A, Z = load_all('main')
    rows = []
    for dec, sub in TASKS:
        rows += run_task(S, dec, sub)
    D = pd.DataFrame(rows)
    D['stable_winner'] = D.first_among_original.fillna(0) >= 95
    D.round(4).to_csv(R + 'd2_levels.csv', index=False)
    return D


if __name__ == '__main__':
    print(main().round(3).to_string())
