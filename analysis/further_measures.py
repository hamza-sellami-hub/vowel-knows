"""Further measures of the same data, added after the tests had been run (exploratory; not tests).
R1  accuracy, Cohen's kappa and Macro-F1 per level, database, main coding, three classes and External against the
    rest, over the 100 divisions of levels_confounds.py (Sections 5.4 and 7).
R2  train on the database, test on Stroomer's new nouns (main coding): accuracy and kappa per level; differences
    between levels with bootstrap intervals (Sections 5.4 and 7).
R3  presence of a suffix (External or Mixed) by last vowel; External share among suffixed plurals (Sections 5.1-5.2).
R6  Test 4 by stratum: Breslow-Day test (Tarone's correction), Fisher test per stratum, CMH without the vowelless
    stratum (Section 5.5).
R8  stem length: share of database stems whose last four segments are the whole stem, or all but one (Section 5.4).
Also counts the vowelless nouns of agentive form in Test 4.
Output: results/further_measures_posthoc.json.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import accuracy_score, cohen_kappa_score
from statsmodels.stats.contingency_tables import StratifiedTable
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import core
import test4_agentive as T4
from levels import keys, last_vowel, tokens
from models import TemplateMatch

RES = core.RES; OUT = RES + 'further_measures_posthoc.json'
LV = core.ORIG + core.EDGE
r2 = lambda x: round(float(x), 4)


def fisher1(t):
    OR, p = fisher_exact(t, alternative='greater'); return dict(table=t, OR=r2(OR), p_one_sided=float(p))


def r1(S):
    out = {}
    for task_ in ('3-way', 'External'):
        y = core.target(S, 'main', task_).values; K = {L: keys(S, L).values for L in LV}
        rows = []
        for s in core.SEEDS:
            sp = core.splits(y, s); r = dict(seed=s)
            for L in LV:
                p = core.cv_pred(K[L], y, sp)
                r[L + '_f1'] = core.macro(y, p); r[L + '_acc'] = accuracy_score(y, p); r[L + '_kappa'] = cohen_kappa_score(y, p)
            pb = core.cv_pred(np.zeros(len(y)), y, sp); r['baseline_acc'] = accuracy_score(y, pb)
            rows.append(r)
        R = pd.DataFrame(rows)
        ref = pd.read_csv(RES + f'levels_splits_main_{task_}.csv')
        assert np.allclose(R[[L + '_f1' for L in LV]].values, ref[LV].values), 'Macro-F1 does not reproduce levels_confounds.py'
        out[task_] = dict(majority_accuracy=r2(R.baseline_acc.mean()),
                          levels={L: dict(macro_f1=r2(R[L + '_f1'].mean()), accuracy=r2(R[L + '_acc'].mean()),
                                          accuracy_sd=r2(R[L + '_acc'].std()), kappa=r2(R[L + '_kappa'].mean())) for L in LV},
                          vocalised_minus_last_vowel=dict(
                              accuracy_mean=r2((R.vocalised_acc - R.last_vowel_acc).mean()),
                              accuracy_share_positive=r2(((R.vocalised_acc - R.last_vowel_acc) > 0).mean()),
                              kappa_mean=r2((R.vocalised_kappa - R.last_vowel_kappa).mean()),
                              kappa_share_positive=r2(((R.vocalised_kappa - R.last_vowel_kappa) > 0).mean())),
                          kappa_winner_counts=R[[L + '_kappa' for L in core.ORIG]].idxmax(axis=1).str.replace('_kappa', '').value_counts().to_dict(),
                          accuracy_winner_counts=R[[L + '_acc' for L in core.ORIG]].idxmax(axis=1).str.replace('_acc', '').value_counts().to_dict())
    return out


def r2_oos(S, Z, B=2000, seed=20261204):
    out = {}
    for task_ in ('3-way', 'External'):
        ytr = core.target(S, 'main', task_).values; yte = core.target(Z, 'main', task_).values
        P = {L: np.array(TemplateMatch().fit(keys(S, L).values, ytr).predict(keys(Z, L).values)[0], dtype=object) for L in LV}
        prng = np.random.default_rng(seed + 1); perms = [prng.permutation(yte) for _ in range(200)]
        ch = {L: float(np.mean([core.macro(yp, P[L]) for yp in perms])) for L in ('vocalised', 'last_vowel', 'abstract_cv')}
        rng = np.random.default_rng(seed); n = len(yte); idx = rng.integers(0, n, (B, n))
        d = {}
        for a, b in (('vocalised', 'last_vowel'), ('vocalised', 'abstract_cv'), ('last_vowel', 'abstract_cv')):
            shift = ch[a] - ch[b]
            bs = np.array([core.macro(yte[i], P[a][i]) - core.macro(yte[i], P[b][i]) for i in idx]) - shift
            bk = np.array([cohen_kappa_score(yte[i], P[a][i]) - cohen_kappa_score(yte[i], P[b][i]) for i in idx])
            d[f'{a} - {b}'] = dict(corrected_f1_diff=r2(core.macro(yte, P[a]) - core.macro(yte, P[b]) - shift),
                                   ci95=[r2(np.quantile(bs, .025)), r2(np.quantile(bs, .975))],
                                   kappa_diff=r2(cohen_kappa_score(yte, P[a]) - cohen_kappa_score(yte, P[b])),
                                   kappa_ci95=[r2(np.quantile(bk, .025)), r2(np.quantile(bk, .975))])
        out[task_] = dict(n=n, majority_accuracy=r2(np.mean(yte == pd.Series(ytr).mode()[0])),
                          levels={L: dict(macro_f1=r2(core.macro(yte, P[L])), accuracy=r2(accuracy_score(yte, P[L])),
                                          kappa=r2(cohen_kappa_score(yte, P[L]))) for L in LV},
                          differences=d)
    return out


def r3(T, coding='main'):
    lv = T.analysisSingularTheme.map(last_vowel); ty = T['type_' + coding]
    suf = ty.isin(['External', 'Mixed']); ext = ty == 'External'
    tab = {v: dict(n=int((lv == v).sum()), suffixed=int((suf & (lv == v)).sum()),
                   external=int((ext & (lv == v)).sum())) for v in ('a', 'i', 'u', 'none')}
    for v in tab:
        tab[v]['external_share_of_suffixed'] = r2(tab[v]['external'] / tab[v]['suffixed']) if tab[v]['suffixed'] else None
    def t2(ev, g1, g2):
        return [[int((ev & (lv == g1)).sum()), int((~ev & (lv == g1)).sum())], [int((ev & (lv == g2)).sum()), int((~ev & (lv == g2)).sum())]]
    sub = suf
    return dict(by_last_vowel=tab,
                suffix_present_a_vs_u=fisher1(t2(suf, 'a', 'u')),
                suffix_present_i_vs_u=fisher1(t2(suf, 'i', 'u')),
                external_i_vs_u=fisher1(t2(ext, 'i', 'u')),
                external_among_suffixed_i_vs_u=fisher1([[int((ext & sub & (lv == 'i')).sum()), int((~ext & sub & (lv == 'i')).sum())],
                                                        [int((ext & sub & (lv == 'u')).sum()), int((~ext & sub & (lv == 'u')).sum())]]))


def r6(M, coding):
    t = T4.test(M, 'sg', T4.amn, coding); strata = t['strata']
    tabs = [np.array(v) for v in strata.values()]
    st = StratifiedTable([x + (0.5 if (x == 0).any() else 0) for x in tabs])
    bd = st.test_equal_odds(adjust=True)
    per = {k: fisher1(v) for k, v in strata.items()}
    vow = [v for k, v in strata.items() if k != 'none']
    ai = [v for k, v in strata.items() if k in ('a', 'i')]
    return dict(strata=strata, per_stratum=per, breslow_day_tarone=dict(chi2=r2(bd.statistic), p=float(bd.pvalue)),
                cmh_all=dict(OR=t['OR_MH'], p_one_sided=t['p']), cmh_without_vowelless=core.mh(vow), cmh_a_i_only=core.mh(ai),
                cmh_without_vowelless_two_sided=core.mh(vow, one_sided=False))


def r8(S):
    n = S.analysisSingularTheme.map(lambda t: len(tokens(t)))
    return dict(n=len(n), last_four_is_whole_theme=r2((n <= 4).mean()), whole_but_one=r2((n == 5).mean()))


def vowelless_count():
    """The vowelless nouns of agentive form among Stroomer's new masculine nouns (Test 4): number, and number External."""
    Z = core.stroomer(); M = Z[Z.gender == 'M']
    g = M.sg.map(T4.amn) & (M.analysisSingularTheme.map(last_vowel) == 'none')
    return int(g.sum()), int((M[g].type_main == 'External').sum())


if __name__ == '__main__':
    S = core.db(); Z = core.stroomer(); Ad = core.adnor(S)
    out = dict(note='Exploratory measures added after the tests had been run. Not tests.')
    out['R1_accuracy_kappa_cv'] = r1(S); print('R1 done', flush=True)
    out['R2_out_of_sample'] = r2_oos(S, Z); print('R2 done', flush=True)
    out['R3_suffix'] = dict(database=r3(S), stroomer_new=r3(Z), adnor_new=r3(Ad))
    M = Z[Z.gender == 'M']
    out['R6_test4'] = dict(main=r6(M, 'main'), robust=r6(M, 'robust'))
    lc = json.load(open(RES + 'levels_confounds.json'))
    out['R6_test4']['test3_database'] = lc['A3']['main']['H_agentive_action (database, one-sided CMH over last-vowel strata)']
    out['R8_theme_length'] = r8(S)
    out['vowelless_am_an'] = dict(zip(('n', 'external_main'), vowelless_count()))
    json.dump(out, open(OUT, 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ('R1_accuracy_kappa_cv',)}, indent=1, default=str)[:3000])
