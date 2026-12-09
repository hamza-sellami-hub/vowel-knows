"""The two decisions (Section 2.3): labels for the database, Adnor's new nouns and Stroomer's new nouns.
  a        suffix (External or Mixed) against none (Internal)
  b        changed stem (Internal or Mixed) against unchanged (External)
  b_prime  among suffixed plurals: changed stem (Mixed) against unchanged (External)
  rev      among plurals with a changed stem: suffix (Mixed) against none (Internal)
Output: results/decisions/decisions.csv (database and Adnor rows only; Stroomer's nouns are not distributed).
"""
from pathlib import Path
import os, sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import decisions as M
from paths import RESULTS

OUT = str(RESULTS / 'decisions') + '/'


def load_all(coding='main'):
    S = M.add_decisions(M.core.db(), coding)
    A = M.add_decisions(M.core.adnor(S), coding)
    Z = M.add_decisions(M.core.stroomer(), coding)
    return S, A, Z


def main():
    os.makedirs(OUT, exist_ok=True)
    S, A, Z = load_all()
    cols = ['analysisSingularTheme', 'type_main', 'type_robust', 'lv', 'a', 'b', 'b_prime', 'rev']
    parts = []
    for name, T in (('database', S), ('adnor_new', A)):
        D = T[cols].copy(); D.insert(0, 'sample', name); D.insert(1, 'row', range(len(D)))
        if name == 'database':
            D['derivation'] = T.wordDerivedCategory.values
        parts.append(D)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT + 'decisions.csv', index=False)
    return out


if __name__ == '__main__':
    o = main(); print(o.groupby('sample').type_main.value_counts())
