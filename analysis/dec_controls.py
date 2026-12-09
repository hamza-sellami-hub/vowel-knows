"""Checks that must be able to fail, run before H1 and H2 (Supplement S3), as first specified.
C-shuffle (training labels permuted), C-identity (a level identical to the label), C-pairing (test stems shifted by
one row), C-subset (a planted a stem in the b' test set), C-bootstrap (test labels permuted).
Two of these failed as specified (C-shuffle, C-bootstrap) and were amended before H1 and H2 were run
(docs/deviations.md); the amended checks are in dec_h1_h2.py.
Output: results/decisions/controls.json. Computes no H1 or H2 quantity on the real labels.
"""
from pathlib import Path
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import decisions as M
from paths import RESULTS
from dec_labels import load_all

OUT = str(RESULTS / 'decisions' / 'controls.json')


def main():
    S, A, Z = load_all()
    res = {}
    rng = np.random.default_rng(777)
    # C-shuffle: training labels permuted (task a), out of sample on Stroomer new; U must be ~0
    us = {lv: [] for lv in ('vocalised', 'last_vowel', 'edge4')}
    for _ in range(200):
        Sp = S.copy(); Sp['a'] = rng.permutation(S['a'].values)
        for lv in us:
            lk, lp, _ = M.oos_losses(Sp, Z, 'a', lv); us[lv].append(M.U(lk, lp))
    res['C_shuffle'] = {lv: dict(mean=float(np.mean(v)), max=float(np.max(v))) for lv, v in us.items()}
    res['C_shuffle']['pass'] = all(abs(d['mean']) < .02 and d['max'] < .05 for d in res['C_shuffle'].values())
    # C-identity: a level equal to the label must reach U close to 1
    S2, Z2 = S.copy(), Z.copy()
    M.core.LEVELS['planted'] = lambda r: r['a']
    lk, lp, _ = M.oos_losses(S2, Z2, 'a', 'planted'); ui = M.U(lk, lp)
    res['C_identity'] = dict(U=float(ui), pass_=bool(ui > .9))
    # C-pairing: test themes shifted by one row; U must collapse
    Zs = Z.copy(); Zs['analysisSingularTheme'] = np.roll(Z.analysisSingularTheme.values, 1)
    lk, lp, _ = M.oos_losses(S, Zs, 'a', 'vocalised'); upair = M.U(lk, lp)
    res['C_pairing'] = dict(U_shifted=float(upair), pass_=bool(upair < .05))
    # C-subset: planted a theme must make the assertion fail; the real subset must pass
    sub = Z[Z.b_prime.notna() & M.iu(Z)]
    M.check_bprime_subset(sub)
    bad = pd.concat([sub, Z[(Z.lv == 'a') & Z.b_prime.notna()].head(1)])
    try:
        M.check_bprime_subset(bad); caught = False
    except AssertionError:
        caught = True
    res['C_subset'] = dict(planted_a_caught=caught, pass_=caught)
    # C-bootstrap: test labels shuffled; U_voc(a) interval and H2 difference interval must cover 0
    Zb = Z.copy(); t = rng.permutation(Z.type_main.values); Zb['type_main'] = t
    Zb = M.add_decisions(Zb.drop(columns=['a', 'b', 'b_prime', 'rev', 'lv']))
    Q = M.h_quantities(S, Zb); bs = M.bootstrap_h(Q, len(Zb), B=500)
    res['C_bootstrap'] = dict(U_a_vocalised_ci=bs['U_a_vocalised_ci'], diff_ci=bs['diff_ci'],
                              pass_=bool(bs['U_a_vocalised_ci'][0] <= 0 <= bs['U_a_vocalised_ci'][1] or bs['U_a_vocalised_ci'][1] < 0)
                              and bool(bs['diff_ci'][0] <= 0 <= bs['diff_ci'][1]))
    res['all_pass'] = bool(res['C_shuffle']['pass'] and res['C_identity']['pass_'] and res['C_pairing']['pass_']
                           and res['C_subset']['pass_'] and res['C_bootstrap']['pass_'])
    json.dump(res, open(OUT, 'w'), indent=1)
    return res


if __name__ == '__main__':
    print(json.dumps(main(), indent=1))
