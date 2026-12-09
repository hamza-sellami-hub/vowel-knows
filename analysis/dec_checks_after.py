"""Two robustness checks made after H1 and H2 had been run (point estimates; Supplement S3). Not tests.
1. The null for b' with the training labels shuffled only among the suffixed i and u stems of the training set,
   which keeps their rate of changed stems (1,000 shuffles, seed 20261212).
2. H1 and H2 under the alternative (ROBUST) coding, with the correction from 300 shuffles of the robust labels of
   the database (seed 20261213).
Output: results/decisions/h2_within_null_posthoc.json and results/decisions/h1_h2_robust_coding_posthoc.json.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import decisions as M
from paths import RESULTS
from dec_labels import load_all

R = RESULTS / 'decisions'


def within_null():
    S, A, Z = load_all()
    one = np.ones(len(Z))
    real = M.h_quantities(S, Z)
    U_real = {k: M.u_weighted(*real[k], one) for k in real}
    Str = S[S['b_prime'].notna() & M.iu(S)].copy()
    Zte = Z[Z['b_prime'].notna() & M.iu(Z)]
    rng = np.random.default_rng(20261212)
    null = []
    for _ in range(1000):
        y = rng.permutation(Str['b_prime'].values)
        lk, lp = M.loglosses(M.keys(Str, 'vocalised').values, y, M.keys(Zte, 'vocalised').values, Zte['b_prime'].values)
        null.append(1 - lk.sum() / lp.sum())
    null = np.array(null)
    h = json.load(open(R / 'h1_h2.json'))
    out = dict(U_real=U_real, null_within_mean=float(null.mean()), null_within_sd=float(null.std()),
               bp_corrected_within=U_real['bp_vocalised'] - float(null.mean()),
               a_corrected=h['point_corrected']['a_vocalised'],
               prior_train_bp=float((Str['b_prime'] == Str['b_prime'].unique()[0]).mean()), bp_values=list(map(str, Str['b_prime'].unique())))
    out['diff_within'] = out['a_corrected'] - out['bp_corrected_within']
    json.dump(out, open(R / 'h2_within_null_posthoc.json', 'w'), indent=1)
    return out


def robust_coding():
    S, A, Z = load_all('robust')
    one = np.ones(len(Z))
    real = M.h_quantities(S, Z); U = {k: M.u_weighted(*real[k], one) for k in real}
    rng = np.random.default_rng(20261213); nul = {k: [] for k in U}
    for _ in range(300):
        Sp = S.copy(); Sp['type_robust'] = rng.permutation(S['type_robust'].values)
        Q = M.h_quantities(M.add_decisions(Sp.drop(columns=['a', 'b', 'b_prime', 'rev', 'lv']), 'robust'), Z)
        for k in U: nul[k].append(M.u_weighted(*Q[k], one))
    corr = {k: U[k] - float(np.mean(v)) for k, v in nul.items()}
    out = dict(coding='robust (25 consonant-final unchanged-stem -an plurals External)', U_raw=U, U_corrected=corr,
               ratio=corr['a_last_vowel'] / corr['a_vocalised'], diff=corr['a_vocalised'] - corr['bp_vocalised'], perms=300, seed=20261213,
               note='post hoc, point estimates only; null permutes type_robust over the database')
    json.dump(out, open(R / 'h1_h2_robust_coding_posthoc.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    print(json.dumps(within_null(), indent=1)); print(json.dumps(robust_coding(), indent=1))
