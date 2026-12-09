"""Comparison of levels on the database (stability over 100 divisions, alternative codings, right edge,
grouped folds, whole word; Sections 5.4, 7 and Supplement S1), training on the database and testing on Stroomer's
new nouns, and the association of the last vowel with the class within gender and origin (Section 5.3).
Includes Test 3 (derived nouns, Section 5.5): agentive and action nouns have an External plural more often than
other nouns with the same last vowel (one-sided Cochran-Mantel-Haenszel test over last-vowel strata, database,
main coding, alpha .05).
Output: results/levels_confounds.json and results/levels_splits_<coding>_<task>.csv.
Run with --selftest for the checks: permuted labels must give no stable winner and no level above chance;
a planted level identical to the label must be the stable winner.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
from core import *
from core import LEVELS


def run(selftest=False):
    S = db(); A = adnor(S); Z = stroomer()
    out = dict(n_database=len(S), n_adnor_new=len(A), n_stroomer_new=len(Z),
               coding_counts={c: S['type_' + c].value_counts().to_dict() for c in ('old', 'main', 'robust')})
    if selftest:
        rng = np.random.default_rng(7); T = S.copy()
        T['type_main'] = rng.permutation(T.type_main.values)
        ch = chance(T, 'main', '3-way', ORIG, n=20)
        R = level_runs(T, 'main', '3-way', ORIG, seeds=SEEDS[:20]); sm = summarise(R, ORIG, ch)
        print('PERMUTED:', sm['wins'], 'stable', sm['stable_winner'], 'above chance', sm['levels_above_chance'],
              {L: sm[L]['corrected_mean'] for L in ORIG})
        T2 = S.copy(); LEVELS['planted'] = lambda r: r['type_main']
        ch2 = chance(T2, 'main', '3-way', ORIG + ['planted'], n=20)
        R2 = level_runs(T2, 'main', '3-way', ORIG + ['planted'], seeds=SEEDS[:20]); sm2 = summarise(R2, ORIG + ['planted'], ch2)
        print('PLANTED:', sm2['wins'], 'stable', sm2['stable_winner'])
        assert sm2['stable_winner'] == 'planted', 'FAIL: planted level not detected'
        assert sm['stable_winner'] is None, 'FAIL: permuted labels give a stable winner'
        print('levels above chance under permuted labels (expected none):', sm['levels_above_chance'])
        assert not sm['levels_above_chance'], 'FAIL: permuted labels above chance'
        print('SELFTEST PASS')
        return
    # A1 stability over 100 divisions; A2 right edge; A4 uncertainty coefficient and kappa
    out['A1_A2_A4'] = {}
    for coding in ('main', 'robust', 'old'):
        for task in ('3-way', 'External'):
            lv = ORIG + EDGE if coding != 'old' else ORIG
            R = level_runs(S, coding, task, lv, xent=(coding == 'main'))
            R.to_csv(RES + f'levels_splits_{coding}_{task}.csv', index=False)
            ch = chance(S, coding, task, lv)
            d = dict(chance=ch, summary=summarise(R, ORIG, ch), all_levels=summarise(R, lv, ch),
                     vocalised_minus=dict((L, pairdiff(R, 'vocalised', L, ch)) for L in lv if L != 'vocalised'),
                     last_vowel_share_of_vocalised_gain=round(float(((R.last_vowel - ch['last_vowel']) / (R.vocalised - ch['vocalised'])).mean()), 3))
            if coding == 'main':
                d['A4'] = {L: dict(U=round(R[L + '_U'].mean(), 4), kappa=round(R[L + '_kappa'].mean(), 4)) for L in lv}
            out['A1_A2_A4'][f'{coding} | {task}'] = d
    # A2 out of sample: train on the database, test on Stroomer's new nouns
    out['A2_oos_stroomer'] = {f'{c} | {t}': oos(S, Z, c, t, ORIG + EDGE) for c in ('main', 'robust') for t in ('3-way', 'External')}
    # A3 last vowel within gender and origin; logistic regression; Test 3
    out['A3'] = a3(S, A, Z)
    # A5 keys on the whole singular word; folds that keep nouns with the same stem together
    W = S.copy(); W['analysisSingularTheme'] = W.whole_word
    out['A5'] = {}
    for task in ('3-way', 'External'):
        Rw = level_runs(S, 'main', task, ORIG, keyframe=W); chw = chance(S, 'main', task, ORIG, keyframe=W)
        g = S.analysisSingularTheme.values
        Rg = level_runs(S, 'main', task, ORIG, groups=g); chg = chance(S, 'main', task, ORIG, groups=g)
        out['A5'][task] = dict(whole_word=summarise(Rw, ORIG, chw), grouped_folds=summarise(Rg, ORIG, chg))
    json.dump(out, open(RES + 'levels_confounds.json', 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str)[:6000])



if __name__ == '__main__':
    run(selftest='--selftest' in sys.argv)
