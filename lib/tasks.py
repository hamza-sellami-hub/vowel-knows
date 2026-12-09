"""Classification tasks over the plural classes.

For the internal-change tasks, the population is nouns with an internal change
(Internal or Mixed, internal_changes present, Suppletion excluded). Within it:
- Ablaut yes/no is restricted to themes with at least one vowel (a vowel to change);
- Medial A yes/no is restricted to themes with at least two consonant slots (a medial position for a).
"""
import pandas as pd
from levels import tokens, VOWELS


def has_vowel(th):
    return any(t in VOWELS for t in tokens(th))


def n_cons(th):
    return sum(t not in VOWELS for t in tokens(th))


def internal_pop(S):
    return S[S.analysisPluralPattern.isin(['Internal', 'Mixed']) & S.internal_changes.notna()
             & (S.internal_changes != 'Suppletion')]


def task(S, name):
    """Return (subset, y) for a named task."""
    if name == '3-way':
        return S, S.analysisPluralPattern
    if name == 'External':
        return S, (S.analysisPluralPattern == 'External').map({True: 'External', False: 'other'})
    M = internal_pop(S)
    if name == '8-way':
        return M, M.internal_changes
    if name == 'Ablaut':
        M = M[M.analysisSingularTheme.map(has_vowel)]
        return M, M.internal_changes.str.contains('Ablaut').map({True: 'Ablaut', False: 'other'})
    if name == 'Medial A':
        M = M[M.analysisSingularTheme.map(n_cons) >= 2]
        return M, M.internal_changes.str.contains('Medial A').map({True: 'Medial A', False: 'other'})
    raise KeyError(name)


TASKS = ['3-way', 'External', '8-way', 'Ablaut', 'Medial A']
