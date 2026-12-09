"""Exploratory counts: the decisions by last vowel and by derivation, under both codings, in the three samples
(D1; Sections 5.1, 5.5, 6.1), and the Internal share among u stems by abstract template (D5; Section 5.6).
Output: results/decisions/d1_counts.csv and results/decisions/d5_island.csv.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import decisions as M
from paths import RESULTS
from levels import abstract_cv
from dec_labels import load_all

R = str(RESULTS / 'decisions') + '/'


def d1():
    rows = []
    for coding in ('main', 'robust'):
        S, A, Z = load_all(coding)
        for name, T in (('database', S), ('adnor_new', A), ('stroomer_new', Z)):
            groups = [('last_vowel', T.lv)]
            if name == 'database':
                groups.append(('derivation', T.wordDerivedCategory.fillna('Underived')))
            for gname, g in groups:
                for val, sub in T.groupby(g.values):
                    r = dict(coding=coding, sample=name, by=gname, value=val, n=len(sub),
                             External=int((sub['type_' + coding] == 'External').sum()),
                             Internal=int((sub['type_' + coding] == 'Internal').sum()),
                             Mixed=int((sub['type_' + coding] == 'Mixed').sum()))
                    r['a_suffix'] = r['External'] + r['Mixed']
                    r['bprime_changed_of_suffixed'] = f"{r['Mixed']}/{r['a_suffix']}"
                    r['rev_suffix_of_changed'] = f"{r['Mixed']}/{r['Internal'] + r['Mixed']}"
                    rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(R + 'd1_counts.csv', index=False)
    return D


def d5():
    S, A, Z = load_all('main')
    rows = []
    for name, T in (('database', S), ('adnor_new', A), ('stroomer_new', Z)):
        U = T[T.lv == 'u'].copy(); U['tmpl'] = U.analysisSingularTheme.map(abstract_cv)
        rows.append(dict(sample=name, template='ALL u themes', n=len(U), Internal=int((U.type_main == 'Internal').sum())))
        for t, sub in U.groupby('tmpl'):
            if len(sub) >= 10:
                rows.append(dict(sample=name, template=t, n=len(sub), Internal=int((sub.type_main == 'Internal').sum())))
    D = pd.DataFrame(rows); D['share_Internal'] = (D.Internal / D.n).round(3)
    D.to_csv(R + 'd5_island.csv', index=False)
    return D


if __name__ == '__main__':
    print(d1().to_string()); print(d5().to_string())
