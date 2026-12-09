"""Test 2 (Section 5.2): among the nouns of Stroomer's dictionary in scope whose singular is neither in the database
nor in Adnor's dictionary (new nouns), stems whose last vowel is a have an External plural more often than stems
whose last vowel is u (one-sided Fisher exact test). Minimum: 30 a stems and 30 u stems. Holm's correction at
alpha .05 together with the three further tests specified on this dictionary, which lie outside the scope of the
paper; their one-sided p-values, as run, are given in OTHER_P.
Labels: those of the annotation program (prepare/prepare_stroomer.py).
Secondary (not decisive): the same test on all nouns in scope; the classes by last vowel.
Output: results/test2_stroomer.json.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from levels import last_vowel
from holm import holm_significant
from paths import STROOMER_SAMPLE, RESULTS
from test1_adnor import fisher

OTHER_P = {'primary (new nouns)': [8.598975728211724e-16, 4.013258533235201e-35, 0.2459],
           'secondary: all in-scope nouns': [4.335443318505097e-21, 5.445664267824491e-46, 0.0001]}


def load_stroomer():
    A = pd.read_csv(STROOMER_SAMPLE, keep_default_na=False, na_values=[''])
    A = A.rename(columns={'sg_theme': 'analysisSingularTheme', 'pattern': 'analysisPluralPattern', 'change': 'internal_changes'}).set_index('noun_id')
    A['analysisSingularTheme'] = A.analysisSingularTheme.astype(str)
    return A


def test(A, others):
    lv = A.analysisSingularTheme.map(last_vowel); ext = A.analysisPluralPattern == 'External'
    t = fisher(ext, lv == 'a', lv == 'u')
    t['minimum_met'] = t['n_group'] >= 30 and t['n_rest'] >= 30
    t['holm_significant'] = holm_significant(t['p_one_sided'], others)
    t['verdict'] = ('confirmed' if t['holm_significant'] else 'not confirmed') if t['minimum_met'] else 'underpowered: descriptive only'
    return {'Test 2': t, 'plural_type_by_last_vowel': pd.crosstab(lv, A.analysisPluralPattern).to_dict(orient='index')}


def main():
    A = load_stroomer()
    new = ~(A.in_db.astype(bool) | A.in_adnor.astype(bool))
    res = dict(n_in_scope=len(A), n_new=int(new.sum()), n_shared=int((~new).sum()))
    res['primary (new nouns)'] = test(A[new], OTHER_P['primary (new nouns)'])
    res['secondary: all in-scope nouns'] = test(A, OTHER_P['secondary: all in-scope nouns'])
    json.dump(res, open(RESULTS / 'test2_stroomer.json', 'w'), indent=1, default=str)
    return res


if __name__ == '__main__':
    print(json.dumps(main(), indent=1, default=str))
