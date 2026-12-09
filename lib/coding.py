"""Coding of the plural classes (Section 2.2 of the paper).

  - Internal: no suffix (the source's own class label is kept).
  - A suffixed plural is External if the vowels of the stem are unchanged; material added only after the stem
    (t, w, aw, iw, j) and consonant-only changes (gemination, labialization) do not count; a stem-final vowel
    that becomes a glide or is lost before a vowel-initial suffix (hiatus) does not count.
  - Otherwise Mixed.
Plurals in -an:
  - MAIN coding: every -an plural (plural stem ends in a that is not the singular stem's own final a) is Mixed,
    the plural A + -n; this includes vowel loss, degemination and lost-glide cases (ifrχan, irkman, igrwan).
  - ROBUST coding: as MAIN, except that an -an plural whose singular theme ends in a consonant and whose plural
    stem is exactly that theme + a (islman, ibzgan, isudan) is External (the suffix reading, Idrissi 2000; Jebbour 1996).
No rule refers to the stem's last vowel.
"""
import re

TOK = re.compile(r'.ʷ?')
V = set('aiu')
GL = {'i': 'j', 'u': 'w'}


def norm(t):
    """Segments with emphasis and labialisation removed and geminates reduced."""
    out = []
    for x in TOK.findall(str(t).replace('!', '').replace('ʷ', '')):
        c = x[0]
        if out and out[-1] == c and c not in V:
            continue
        out.append(c)
    return out


def base_rule(sg_theme, pl_theme, pattern):
    """The rule above, for plurals other than -an plurals."""
    if pattern not in ('External', 'Mixed'):
        return pattern
    a, b = norm(sg_theme), norm(pl_theme)
    if a and a[-1] in V and b[:len(a)] != a:
        if a[-1] in GL and b[:len(a)] == a[:-1] + [GL[a[-1]]]:
            a = a[:-1] + [GL[a[-1]]]
        elif b[:len(a) - 1] == a[:-1] and (len(b) == len(a) - 1 or b[len(a) - 1] not in V):
            return 'External'          # stem-final vowel lost before the suffix (hiatus)
    return 'External' if b[:len(a)] == a else 'Mixed'


def plural_stem(word, sg_theme, feminine):
    """Plural stem read off the plural word: drop final n, then the state prefix (t + vowel for feminines)."""
    raw = str(word).replace('!', '').replace('ʷ', '').strip()
    if not raw.endswith('n'):
        return None
    w = norm(raw[:-1])                 # strip the suffix n before reducing geminates (idinann = dinan + n)
    if feminine and w[:1] == ['t']:
        w = w[1:]
    T = norm(sg_theme)
    if T and T[0] in V:             # stem-initial vowel: kept in the theme
        return w
    return w[1:] if w and w[0] in V else w


def code(sg_theme, pl_theme, pattern, word, feminine, version):
    """version: 'main' or 'robust'. word = the plural word the pattern refers to."""
    if pattern not in ('External', 'Mixed'):
        return pattern
    T = norm(sg_theme)
    P = plural_stem(word, sg_theme, feminine) if isinstance(word, str) else None
    is_an = P is not None and P[-1:] == ['a'] and P != T
    if is_an:
        if version == 'robust' and T and T[-1] not in V and P == T + ['a']:
            return 'External'
        return 'Mixed'
    return base_rule(sg_theme, pl_theme, pattern)
