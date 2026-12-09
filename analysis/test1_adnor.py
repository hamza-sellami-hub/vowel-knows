"""Test 1 (Section 5.2): among the nouns of Adnor's dictionary whose singular is not in the database, stems whose
last vowel is a have an External plural more often than stems whose last vowel is u (one-sided Fisher exact test).
Minimum: 30 a stems and 30 u stems. Holm's correction at alpha .05 together with the one further test specified on
this dictionary, which lies outside the scope of the paper; its one-sided p-value, as run, is given in OTHER_P.
Labels: those of the annotation program (data/adnor/adnor_annotated.csv).
Secondary (not decisive): the same test on all nouns and on the nouns shared with the database; the classes by last
vowel; Macro-F1 of template match on the last vowel for External against the rest (10-fold).
Output: results/test1_adnor.json.
"""
import sys, json, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, norm
from sklearn.metrics import f1_score
from data import load_nouns, folds
from levels import last_vowel
from models import TemplateMatch
from holm import holm_significant
from paths import ADNOR_ANNOTATED, RESULTS

OTHER_P = [0.06007151948537727]


def load_adnor():
    """The Adnor nouns in scope, with the column names of the database used by levels.py."""
    A = pd.read_csv(ADNOR_ANNOTATED)
    A = A[A.scope == 'in'].copy()
    A = A.rename(columns={'sg_theme': 'analysisSingularTheme', 'pattern': 'analysisPluralPattern',
                          'change': 'internal_changes'}).set_index('adnor_row')
    A['analysisSingularTheme'] = A.analysisSingularTheme.astype(str)
    return A


def fisher(event, group, rest):
    """One-sided: is the event more frequent in `group` than in `rest`? (boolean Series on the same index)"""
    a, b = int((event & group).sum()), int((~event & group).sum())
    c, d = int((event & rest).sum()), int((~event & rest).sum())
    p = float(fisher_exact([[a, b], [c, d]], alternative='greater')[1])
    aa, bb, cc, dd = (x + .5 for x in (a, b, c, d)) if 0 in (a, b, c, d) else (a, b, c, d)
    lor = math.log(aa * dd / (bb * cc)); se = math.sqrt(1/aa + 1/bb + 1/cc + 1/dd); z = norm.ppf(.975)
    return dict(table=[[a, b], [c, d]], n_group=a + b, n_rest=c + d, rate_group=a / (a + b) if a + b else None,
                rate_rest=c / (c + d) if c + d else None, p_one_sided=p,
                odds_ratio=math.exp(lor), or_95ci=[math.exp(lor - z * se), math.exp(lor + z * se)])


def test(A):
    lv = A.analysisSingularTheme.map(last_vowel)
    ext = A.analysisPluralPattern == 'External'
    return fisher(ext, lv == 'a', lv == 'u'), pd.crosstab(lv, A.analysisPluralPattern).to_dict(orient='index')


def main():
    A = load_adnor()
    S = load_nouns()
    dbsg = set(S.word1MSF.dropna().str.replace('!', '')) | set(S.word5FSF.dropna().str.replace('!', ''))
    shared = A.sg.isin(dbsg)
    res = dict(n_all=len(A), n_new=int((~shared).sum()), n_shared=int(shared.sum()))
    t, tab = test(A[~shared])
    t['minimum_met'] = t['n_group'] >= 30 and t['n_rest'] >= 30
    t['holm_significant'] = holm_significant(t['p_one_sided'], OTHER_P)
    t['verdict'] = ('confirmed' if t['holm_significant'] else 'not confirmed') if t['minimum_met'] else 'underpowered: descriptive only'
    res['primary (nouns not in the database)'] = {'Test 1': t, 'plural_type_by_last_vowel': tab}
    for label, sub in (('secondary: all nouns', A), ('secondary: shared nouns', A[shared])):
        st, stab = test(sub); res[label] = {'Test 1': st, 'plural_type_by_last_vowel': stab}
    N = A[~shared]; y = (N.analysisPluralPattern == 'External').map({True: 'External', False: 'other'})
    k = N.analysisSingularTheme.map(last_vowel).values; pred = np.empty(len(y), dtype=object)
    for tr, te in folds(y):
        m = TemplateMatch().fit(list(k[tr]), list(y.values[tr])); pred[te] = m.predict(list(k[te]))[0]
    res['secondary: External yes/no from last vowel (new nouns)'] = dict(
        macro_f1=float(f1_score(y, pred, average='macro')), accuracy=float((pred == y.values).mean()),
        majority_rate=float(max((y == 'External').mean(), (y != 'External').mean())))
    json.dump(res, open(RESULTS / 'test1_adnor.json', 'w'), indent=1, default=str)
    return res


if __name__ == '__main__':
    print(json.dumps(main(), indent=1, default=str))
