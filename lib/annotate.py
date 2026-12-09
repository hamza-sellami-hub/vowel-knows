"""Annotation program for singular/plural pairs, in the scheme of the database (Section 3.2 of the paper).

Proposes, for a singular and plural (IPA, emphasis removed): singular theme, plural theme, plural pattern
(External / Internal / Mixed), plural suffix, and internal change (Ablaut, Medial A, Final A, Ablaut + Medial A,
Ablaut + Final A, Final Vw, Insert C, Templatic). Every proposal carries a confidence flag.
Run as a script, it is checked against the database's own labels (validate_on_database()).
"""
import re
TOK = re.compile(r'.ʷ?')
V = set('aiu')


def toks(s):
    return TOK.findall(s)


def strip_prefix(sg, pl, fem):
    """Return (sg_body, pl_body, note). Masculine: state vowel; feminine: t + state vowel and final -t."""
    note = []
    if fem:
        if sg.startswith('t'): sg = sg[1:]
        if pl.startswith('t'): pl = pl[1:]
        if sg.endswith('t') and not pl.rstrip('n').rstrip('i').endswith('t'):
            sg = sg[:-1]
    s0, p0 = (sg[:1], pl[:1])
    if s0 == 'a' and p0 in ('i', 'u'):
        sg, pl = sg[1:], pl[1:]
    elif s0 in V and s0 == p0:
        # El Hamdi (2018: 33-34, 106-107): a vowel that stays constant (does not alternate in the plural) is
        # radical, part of the theme: u- (udm/udmawn) and a- (abbaj/abbajn). For i- the plural prefix is also i-,
        # so constancy cannot be seen: database rule, i + C + V radical (iʁil), i + CC prefix (issgni); flagged.
        if s0 == 'i':
            if len(toks(sg)) > 2 and toks(sg)[1] not in V and toks(sg)[2] not in V:
                sg, pl = sg[1:], pl[1:]
                note.append('i- taken as prefix (i + CC)')
            else:
                note.append('i- taken as radical (i + C + V)')
    elif s0 in V and p0 in V and s0 != p0:
        sg, pl = sg[1:], pl[1:]; note.append(f'prefix {s0}- / {p0}-')
    elif s0 not in V and p0 == 'i':
        pl = pl[1:]; note.append('singular has no state vowel')
    return sg, pl, note


SUFFIXES = {False: ['n'], True: ['in', 'n']}   # database convention: a, w, t before -n are stem material


def skeleton(t):
    return ''.join('V' if x in V else 'C' for x in toks(t))


def change(T, P):
    """Internal change from singular theme T to plural theme P (no suffix)."""
    t, p = toks(T), toks(P)
    if t == p:
        return None
    degem = lambda x: [y for i, y in enumerate(x) if i == 0 or y != x[i - 1]]
    plain = lambda x: [y.replace('ʷ', '') for y in x]
    td, pd_ = plain(degem(t)), plain(degem(p))
    if td == pd_:
        return None                                     # gemination / labialisation only: no change
    # database: w inserted before a final vowel, or final i/u read as a glide, is External (gnna -> gnwa, kru -> krwa)
    if td and td[-1] in V and len(pd_) == len(td) + 1 and pd_[-1] in V and pd_[-2] == 'w' and pd_[:-2] == td[:-1]:
        return None
    if td and td[-1] in ('i', 'u') and pd_ == td[:-1] + [{'i': 'j', 'u': 'w'}[td[-1]]]:
        return None
    cons_ = lambda x: [y for y in x if y not in V]
    # database: final a with medial vowels lost/changed is Final A (gllid -> glda, ʁʷmmir -> ʁʷmra, qlmun -> qʷlma)
    if pd_ and pd_[-1] == 'a' and td and td[-1] not in V and cons_(pd_[:-1]) == cons_(td) and cons_(pd_[:-1]) and pd_[:-1] != td:
        if all(y not in V for y in pd_[:-1]) or [y for y in pd_[:-1] if y in V] == []:
            return 'Final A'
    if cons_(td) == cons_(pd_) and len(td) == len(pd_) and td != pd_:
        return 'Ablaut'                                 # same skeleton after degemination, vowels differ (fud -> fadd)
    # database convention: a vowel-final stem that only adds a glide (w, j), with or without changing
    # its final vowel, is External (mksa -> mksaw, mkli -> mklaw, mrdi -> mrdij)
    if t and t[-1] in V and len(p) == len(t) + 1 and p[-1] in ('w', 'j') and p[-2] in V and p[:len(t) - 1] == t[:-1]:
        return None
    cons = lambda x: [y for y in x if y not in V]
    if cons(t) == cons(p) or [y.replace('ʷ', '') for y in cons(t)] == [y.replace('ʷ', '') for y in cons(p)]:
        if len(t) == len(p):
            return 'Ablaut'
        if len(p) == len(t) + 1 and p[-1] == 'a':
            return 'Final A' if p[:-1] == t else 'Ablaut + Final A'
        if len(p) == len(t) + 1 and 'a' in p:
            for i, x in enumerate(p):
                if x == 'a' and p[:i] + p[i + 1:] == t:
                    return 'Medial A'
            for i, x in enumerate(p):
                if x == 'a' and len(p[:i] + p[i + 1:]) == len(t) and skeleton(''.join(p[:i] + p[i + 1:])) == skeleton(T):
                    return 'Ablaut + Medial A'
        if len(p) == len(t) - 1 and skeleton(P) != skeleton(T):
            return 'Templatic'
        return 'Templatic'
    ct, cp = [y.replace('ʷ', '') for y in cons(t)], [y.replace('ʷ', '') for y in cons(p)]
    if ct and sum(min(ct.count(x), cp.count(x)) for x in set(ct)) < len(ct) / 2:
        return 'Suppletion'
    if p[:len(t)] == t and p[len(t):] in (['w'], ['t']):
        return 'Insert C'
    if len(p) >= 2 and p[-1] == 'w' and p[-2] in V:
        return 'Final Vw'
    if p[-1:] == ['t'] and cons(p[:-1]) == cons(t):
        return 'Insert C'
    return 'Templatic'


def annotate(sg, pl, fem):
    sg, pl = sg.replace('!', ''), pl.replace('!', '')
    if fem and sg.endswith('tt') and len(sg) > 3:
        # -t-t = stem dental + feminine t; the plural shows the stem (tamnitt/timnidin, tagartt/tagarin)
        cands = [annotate_one(sg[:-2] + 'dt', pl, fem), annotate_one(sg, pl, fem, keep_tt=True), annotate_one(sg[:-1], pl, fem)]
        rank = lambda a: (a['change'] is None) * 3 + (a['change'] in ('Ablaut', 'Medial A', 'Final A')) * 2 - (a['change'] in ('Templatic', 'Suppletion')) * 2
        return max(cands, key=rank)
    return annotate_one(sg, pl, fem)


def annotate_one(sg, pl, fem, keep_tt=False):
    T, Pb, note = strip_prefix(sg, pl, fem)
    best = None
    for s in [''] + SUFFIXES[fem]:
        if s and not Pb.endswith(s):
            continue
        P = Pb[:len(Pb) - len(s)] if s else Pb
        if not P:
            continue
        ch = change(T, P)
        score = (ch is None) * 2 + (ch in ('Ablaut', 'Medial A', 'Final A')) * 1 - (ch == 'Templatic') * 2 + (s != '') * 0.5
        if best is None or score > best[0]:
            best = (score, s, P, ch)
    _, suf, P, ch = best
    tt = toks(T)
    if not suf and ch is None and tt and tt[-1] in ('i', 'u') and P == ''.join(tt[:-1]) + 'a' + {'i': 'j', 'u': 'w'}[tt[-1]]:
        ch = 'Medial A'          # database convention: nrbi -> nrbaj (final i read as glide j, a inserted)
    if suf and ch is None:
        pat = 'External'
    elif suf:
        pat = 'Mixed'
    else:
        pat = 'Internal' if ch else 'Unchanged'
    flag = list(note)
    if ch in ('Templatic', None) and not suf:
        flag.append('no suffix and no clear change')
    if ch == 'Templatic':
        flag.append('templatic or unclassified: check')
    return dict(sg_theme=T, pl_theme=P, suffix=suf, pattern=pat, change=ch, flag='; '.join(flag))


def validate_on_database():
    import pandas as pd
    from paths import DATABASE_CLEAN
    P = pd.read_csv(DATABASE_CLEAN); S = P[P.in_scope_A == True]
    rows = []
    for _, r in S.iterrows():
        if isinstance(r.word1MSF, str) and isinstance(r.word3MPF, str):
            a = annotate(r.word1MSF, r.word3MPF, fem=False)
        elif isinstance(r.word5FSF, str) and isinstance(r.word7FPF, str):
            a = annotate(r.word5FSF, r.word7FPF, fem=True)
        else:
            continue
        rows.append(dict(a, gold_pattern=r.analysisPluralPattern, gold_change=r.internal_changes if isinstance(r.internal_changes, str) else None,
                         gold_T=r.analysisSingularTheme, gold_P=r.analysisPluralTheme))
    d = pd.DataFrame(rows)
    d['ok_pat'] = d.pattern == d.gold_pattern
    d['ok_ch'] = d.change.fillna('-') == d.gold_change.fillna('-')
    d['ok_T'] = d.sg_theme == d.gold_T.str.replace('!', '')
    return d


if __name__ == '__main__':
    import pandas as pd
    d = validate_on_database()
    print(len(d), 'database nouns; pattern agreement', round(d.ok_pat.mean(), 3), 'change', round(d.ok_ch.mean(), 3), 'theme', round(d.ok_T.mean(), 3))
    print(pd.crosstab(d.gold_pattern, d.pattern))
    print(pd.crosstab(d.gold_change.fillna('-'), d.change.fillna('-')))
