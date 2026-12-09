"""The decisions and the last-vowel odds ratios for decision (a), by source, and by region of the single cited
source among Stroomer's new nouns (cells of at least 20 nouns; D4, exploratory; Section 5.3). Woolf interval,
0.5 added to every cell if a cell is 0. Regions come from work/varieties.csv (prepare/stroomer_regions.py).
Output: results/decisions/d4_variation.csv.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import decisions as M
from paths import RESULTS, STROOMER_REGIONS
from dec_labels import load_all

R = str(RESULTS / 'decisions') + '/'


def orr(T, g1, g2):
    s1 = int((T[T.lv == g1].a == 'suffix').sum()); n1 = int((T.lv == g1).sum())
    s2 = int((T[T.lv == g2].a == 'suffix').sum()); n2 = int((T.lv == g2).sum())
    if min(n1, n2) < 20:
        return dict(n1=n1, n2=n2, OR=None)
    t = np.array([[s1, n1 - s1], [s2, n2 - s2]], float)
    if (t == 0).any():
        t += .5
    o = t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0]); se = np.sqrt((1 / t).sum())
    p = fisher_exact([[s1, n1 - s1], [s2, n2 - s2]], alternative='greater')[1]
    return dict(n1=n1, n2=n2, suffix1=s1, suffix2=s2, OR=o, lo=o * np.exp(-1.96 * se), hi=o * np.exp(1.96 * se), p_one_sided=p)


def main():
    S, A, Z = load_all('main')
    rows = []
    groups = [('database', 'all', S), ('adnor_new', 'all', A), ('stroomer_new', 'all', Z)]
    V = pd.read_csv(STROOMER_REGIONS)
    V = V[(V.list == 'stroomer') & (V.plural_tied_to_variety == True)][['noun_id', 'region']]
    Zr = Z.merge(V, on='noun_id', how='inner')
    region_col = 'region (single cited source, work/varieties.csv)'
    for reg, sub in Zr.groupby('region'):
        groups.append(('stroomer_new', str(reg), sub))
    for src, reg, T in groups:
        base = dict(sample=src, region=reg, n=len(T), External=int((T.type_main == 'External').sum()),
                    Internal=int((T.type_main == 'Internal').sum()), Mixed=int((T.type_main == 'Mixed').sum()))
        for g1, g2 in (('a', 'u'), ('i', 'u')):
            r = dict(base); r['contrast'] = f'{g1} vs {g2}'; r.update(orr(T, g1, g2)); rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(R + 'd4_variation.csv', index=False)
    return D, region_col


if __name__ == '__main__':
    d, rc = main(); print('region column:', rc); print(d.round(3).to_string())
