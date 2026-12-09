"""Test 4 (Section 5.5): among Stroomer's new masculine nouns, nouns of agentive form have an External plural more often
than other nouns with the same last vowel.
Group: the singular begins with am- or an- (emphasis mark removed); feminine tam-/tan- are not included, and action
nouns are not tested (they cannot be identified by form). Class: main coding (coding.py).
Test: one-sided Cochran-Mantel-Haenszel test over last-vowel strata (a, i, u, none), with continuity correction
(core.mh). Confirmed if p < .05 and the common odds ratio > 1. Minimum: 30 nouns in the group.
Secondary (not decisive): the alternative (ROBUST) coding; the narrower rule am-/an- followed by a consonant; pooled Fisher.
Known before the run: the group sizes (321 by the rule; by last vowel a 97, i 57, none 37, u 130; 284 by the narrower
rule) and the classes by last vowel in Stroomer's new nouns.
Run with --selftest for the check on the database: with the group labels shuffled within strata 500 times, the
share of runs that confirm must be near .05 (at most .08).
Output: results/test4_agentive.json.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import core
from paths import RESULTS

OUT = RESULTS / 'test4_agentive.json'
V = set('aiu')


def amn(w):
    return str(w).replace('!', '').strip().startswith(('am', 'an'))


def amnC(w):
    w = str(w).replace('!', '').strip()
    return w.startswith(('am', 'an')) and len(w) > 2 and w[2] not in V


def test(T, sgcol, rule, coding):
    lv = T.analysisSingularTheme.map(core.last_vowel).values
    g = T[sgcol].map(rule).values.astype(bool); e = (T['type_' + coding] == 'External').values
    tabs = core.strat_tables(e, g, lv)
    r = core.mh(tabs)
    pooled = [[int((e & g).sum()), int((~e & g).sum())], [int((e & ~g).sum()), int((~e & ~g).sum())]]
    return dict(n_group=int(g.sum()), n=len(T), strata=dict(zip(sorted(set(lv)), tabs)), **r,
                pooled=pooled, pooled_fisher_p=float(fisher_exact(pooled, alternative='greater')[1]),
                confirmed=bool(r['p'] < .05 and r['OR_MH'] > 1))


def selftest():
    S = core.db(); M = S[S.gender == 'M'].copy()
    print('database, rule, MAIN:', {k: v for k, v in test(M, 'word1MSF', amn, 'main').items() if k != 'strata'})
    rng = np.random.default_rng(20261209); lv = M.analysisSingularTheme.map(core.last_vowel).values
    e = (M.type_main == 'External').values; g0 = M.word1MSF.map(amn).values.astype(bool); hits = 0
    for _ in range(500):
        g = g0.copy()
        for s in sorted(set(lv)):
            idx = np.where(lv == s)[0]; g[idx] = rng.permutation(g[idx])
        r = core.mh(core.strat_tables(e, g, lv)); hits += (r['p'] < .05 and r['OR_MH'] > 1)
    print('fault control: share confirmed under shuffled groups =', hits / 500)
    assert hits / 500 <= .08, 'fault control failed'
    print('SELFTEST PASS')


def run():
    Z = core.stroomer(); M = Z[Z.gender == 'M'].copy()
    res = dict(population=len(M))
    res['primary (am-/an-, MAIN)'] = p = test(M, 'sg', amn, 'main')
    p['minimum_met'] = p['n_group'] >= 30
    res['verdict'] = ('confirmed' if p['confirmed'] else 'not confirmed') if p['minimum_met'] else 'underpowered'
    res['secondary: ROBUST'] = test(M, 'sg', amn, 'robust')
    res['secondary: am-/an- + consonant, MAIN'] = test(M, 'sg', amnC, 'main')
    json.dump(res, open(OUT, 'w'), indent=1, default=str)
    return res


if __name__ == '__main__':
    selftest() if '--selftest' in sys.argv else print(json.dumps(run(), indent=1, default=str))
