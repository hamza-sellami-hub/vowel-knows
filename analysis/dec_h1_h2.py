"""H1 and H2 (Sections 5.4 and 6.2), with the checks as amended before the run (docs/specifications.md).
U is corrected by subtracting its mean over 1,000 permutations of the training labels (seed 20261209).
The amended C-shuffle compares that correction with 50 further permutations (seed 20261210), within 3 standard
errors; the amended C-bootstrap requires that one further permutation (seed 20261211) confirm neither hypothesis.
H1: U(last vowel) >= .5 x U(vocalized template) for the suffix decision (a).
H2: U(vocalized template, a) - U(vocalized template, b' among suffixed i and u stems) > 0.
Training: the 1,047 database nouns; test: Stroomer's 2,643 new nouns; 97.5% intervals from 2,000 resamples of the
test nouns (seed 20261208). Confirmed if the interval lies entirely above the threshold.
Output: results/decisions/controls_amended2.json and results/decisions/h1_h2.json.
"""
from pathlib import Path
import sys, os, json
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import decisions as M
from paths import RESULTS
from dec_labels import load_all

R = str(RESULTS / 'decisions') + '/'
KEYS = ('a_last_vowel', 'a_vocalised', 'bp_vocalised')


def permuted(S, rng):
    Sp = S.copy(); Sp['type_main'] = rng.permutation(S.type_main.values)
    return M.add_decisions(Sp.drop(columns=['a', 'b', 'b_prime', 'rev', 'lv']))


def null_vals(S, Z, seed, n):
    rng = np.random.default_rng(seed); one = np.ones(len(Z)); v = {k: [] for k in KEYS}
    for _ in range(n):
        Q = M.h_quantities(permuted(S, rng), Z)
        for k in KEYS:
            v[k].append(M.u_weighted(*Q[k], one))
    return {k: np.array(x) for k, x in v.items()}


def corrected_boot(Q, corr, n, B=2000, seed=20261208, level=.975):
    rng = np.random.default_rng(seed); one = np.ones(n)
    pt = {k: M.u_weighted(*Q[k], one) - corr[k] for k in KEYS}
    Rr, D, Ua = [], [], []
    for _ in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        u = {k: M.u_weighted(*Q[k], w) - corr[k] for k in KEYS}
        Rr.append(u['a_last_vowel'] / u['a_vocalised']); D.append(u['a_vocalised'] - u['bp_vocalised']); Ua.append(u['a_vocalised'])
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    q = lambda x: [float(np.quantile(x, lo)), float(np.quantile(x, hi))]
    return dict(point_corrected=pt, ratio=pt['a_last_vowel'] / pt['a_vocalised'], ratio_ci=q(Rr),
                diff=pt['a_vocalised'] - pt['bp_vocalised'], diff_ci=q(D), U_a_vocalised_ci=q(Ua))


def main():
    first = json.load(open(R + 'controls.json'))
    assert first['C_identity']['pass_'] and first['C_pairing']['pass_'] and first['C_subset']['pass_']
    S, A, Z = load_all(); n = len(Z)
    v1000 = null_vals(S, Z, 20261209, 1000); v50 = null_vals(S, Z, 20261210, 50)
    corr = {k: float(v1000[k].mean()) for k in KEYS}
    # amendment 2: C-shuffle within 3 SE of the Monte Carlo error
    se = {k: float(np.sqrt(v1000[k].std(ddof=1) ** 2 / 1000 + v50[k].std(ddof=1) ** 2 / 50)) for k in KEYS}
    cs = {k: dict(diff=float(v50[k].mean() - corr[k]), se=se[k], z=float((v50[k].mean() - corr[k]) / se[k])) for k in KEYS}
    # amended C-bootstrap: one further permutation; no hypothesis may be confirmed
    Qn = M.h_quantities(permuted(S, np.random.default_rng(20261211)), Z)
    bn = corrected_boot(Qn, corr, n, B=500)
    ctrl = dict(correction=corr, C_shuffle_corrected_means=cs, C_shuffle_pass=all(abs(v['z']) < 3 for v in cs.values()),
                C_bootstrap=dict(U_a_vocalised_ci=bn['U_a_vocalised_ci'], diff_ci=bn['diff_ci'], ratio_ci=bn['ratio_ci']),
                C_bootstrap_pass=bool(bn['U_a_vocalised_ci'][0] <= 0 <= bn['U_a_vocalised_ci'][1] and not bn['diff_ci'][0] > 0))
    ctrl['all_pass'] = bool(ctrl['C_shuffle_pass'] and ctrl['C_bootstrap_pass'])
    json.dump(ctrl, open(R + 'controls_amended2.json', 'w'), indent=1)
    if not ctrl['all_pass']:
        print(json.dumps(ctrl, indent=1)); raise SystemExit('amended controls failed: H1/H2 not run')
    # H1 and H2 on the real labels
    Q = M.h_quantities(S, Z)
    raw = {k: M.u_weighted(*Q[k], np.ones(n)) for k in KEYS}
    b = corrected_boot(Q, corr, n)
    h1 = 'confirmed' if b['ratio_ci'][0] >= .5 else ('falsified' if b['ratio_ci'][1] < .5 else 'inconclusive')
    h2 = 'confirmed' if b['diff_ci'][0] > 0 else ('falsified' if b['diff_ci'][1] <= 0 else 'inconclusive')
    nb = int((Z.b_prime.notna() & M.iu(Z)).sum())
    res = dict(n_test=n, n_test_bprime_iu=nb, U_raw=raw, correction=corr, **b, H1=h1, H2=h2,
               settings=dict(B=2000, seed=20261208, level=.975, null_perms=1000, null_seed=20261209))
    json.dump(res, open(R + 'h1_h2.json', 'w'), indent=1)
    return ctrl, res


if __name__ == '__main__':
    c, r = main(); print(json.dumps(c, indent=1)); print(json.dumps(r, indent=1))
