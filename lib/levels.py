"""Levels of representation of the Tashlhiyt singular stem (Section 4.1 of the paper).

Keys are computed on the singular stem (`analysisSingularTheme`: state prefix and feminine
t...t removed). A labialized consonant (Cʷ) is one consonant slot, a geminate is two slots,
and emphasis and labialization are not part of any key. Gender and derivational category
are separate levels.
"""
import re

TOK = re.compile(r'.ʷ?')
VOWELS = set('aiu')


def tokens(theme):
    return TOK.findall(theme)


def consonant_count(theme):
    """Root level, as in Nirheche (2026): number of consonant slots, e.g. 'CCC'."""
    return 'C' * sum(t not in VOWELS for t in tokens(theme))


def abstract_cv(theme):
    """Abstract CV template: slots only, no vowel quality, e.g. biks -> CVCC."""
    return ''.join('V' if t in VOWELS else 'C' for t in tokens(theme))


def vocalised(theme):
    """Vocalised template: consonant slots plus vowel quality, e.g. biks -> CiCC."""
    return ''.join(t if t in VOWELS else 'C' for t in tokens(theme))


def melody(theme):
    """Vowel melody alone: the vowels in order, no skeleton; '∅' if the theme has none."""
    v = ''.join(t for t in tokens(theme) if t in VOWELS)
    return v or '∅'


def last_vowel(theme):
    """The last vowel of the theme (wherever it stands), or 'none'."""
    v = [t for t in tokens(theme) if t in VOWELS]
    return v[-1] if v else 'none'


LEVELS = {
    'consonant_count': lambda r: consonant_count(r['analysisSingularTheme']),
    'abstract_cv': lambda r: abstract_cv(r['analysisSingularTheme']),
    'vocalised': lambda r: vocalised(r['analysisSingularTheme']),
    'melody': lambda r: melody(r['analysisSingularTheme']),
    'last_vowel': lambda r: last_vowel(r['analysisSingularTheme']),
    'lh': lambda r: str(r['p_stem_sing_LH']),
    'foot': lambda r: str(r['p_stem_sing_foot']),
    'derivation': lambda r: str(r['wordDerivedCategory']),
    'gender': lambda r: str(r['analysisGender2Category']),
}


def keys(df, level):
    """Representation of every noun in df at one level (a pandas Series)."""
    return df.apply(LEVELS[level], axis=1)
