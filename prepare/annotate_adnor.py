"""The nouns of Adnor's dictionary (Adnor 2004): transcription of the database, scope and annotation (Section 3.2).

Input: data/adnor/adnor_raw.csv (1,495 entries transcribed from the dictionary; see data/adnor/README.md).
Output: data/adnor/adnor_annotated.csv.
Conversions (Adnor's key, PDF p. 8, and the database's symbols): lemma letters already mapped in headword_ipa;
plain j inside brackets = ʒ; y = glide j; ɣ -> ʁ; x -> χ; underlining (U+0332) -> emphatic column, removed
from the form; homonym subscripts and digits removed. Variants 'a | b': the first is used, the rest are kept.
This script only prepares and labels the data.
"""
import re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import pandas as pd
from annotate import annotate
from paths import DATA, ADNOR_ANNOTATED

SUB = str.maketrans('', '', '₁₂₃0123456789')


def clean(form):
    if not isinstance(form, str) or not form.strip():
        return None, False, []
    parts = [p.strip() for p in form.split('|')]
    out = []
    emph = '̲' in form
    for p in parts:
        p = p.replace('̲', '').translate(SUB)
        p = p.replace('j', 'ʒ').replace('y', 'j').replace('ɣ', 'ʁ').replace('o', 'ʁ').replace('x', 'χ').replace('-', '')
        out.append(unicodedata.normalize('NFC', p))
    return out[0], emph, out[1:]


def scope(sg, pl, raw_pl):
    """The plural decides. In if the plural is Berber-made (vowel prefix i-/u-/a-, or t + vowel
    for feminines); out if the plural is Arabic (-at plural or Arabic broken plural with no Berber prefix),
    if the plural drops a singular i- (adjective-type: ibasl -> basln), for id- plurals and for multi-word entries."""
    if ' ' in sg or ' ' in pl:
        return 'out', 'multi-word entry'
    if isinstance(raw_pl, str) and raw_pl.strip().startswith('id'):
        return 'out', 'id- plural'
    if pl.startswith('istt') or pl.startswith('ist'):
        return 'out', 'istt- plural (kinship type, like id-)'
    berber = pl[:1] in ('i', 'u', 'a') or (pl[:1] == 't' and pl[1:2] in ('i', 'u', 'a'))
    if sg[:1] == 'i' and pl[:1] != 'i' and not pl.startswith('t'):
        return 'out', 'plural drops the singular i- (adjective type)'
    if not berber or (pl.endswith('at') and not pl.endswith('atin')):
        return 'out', 'Arabic plural'
    return 'in', 'Berber-made plural'


# Decisions on single rows, by row of adnor_raw.csv (0-based)
MANUAL = {
    291: dict(pattern='Mixed', change='Final A', why='consonant change as printed (amzzuʁ/imzgan): -an plural + internal change'),
    370: dict(pattern='Mixed', change='Final A', why='consonant change as printed (asqur/isʁʷran): -an plural + internal change'),
    1318: dict(pattern='Mixed', change='Templatic', why='consonant change as printed (tasqurt/tisʁʷrin): -in plural + internal change'),
    357: dict(pattern='Mixed', change='Templatic', why='consonant change (asiʁaʁ/isiʁajn): -n plural + internal change'),
    430: dict(pattern='Mixed', change='Final A', why='ajdi/idan: -an plural + internal change'),
    435: dict(pattern='Mixed', change='Final A', why='ajjis/isan: -an plural + internal change'),
    450: dict(pattern='Internal', change='Templatic', why='azʕbud/izʕdab: no suffix, metathesis + vowel change'),
    424: dict(scope='out', why='no overt plural change (aχʷsas/aχʷsas)'),
    157: dict(scope='out', why='no overt plural change (aʒwaʁʁan/iʒwaʁʁan)'),
}


if __name__ == '__main__':
    d = pd.read_csv(DATA / 'adnor' / 'adnor_raw.csv')
    rows = []
    for i, r in d.iterrows():
        sg, e1, sg_alt = clean(r.headword_ipa)
        pl, e2, pl_alt = clean(r.plural)
        if pl is None:
            continue
        fem = ('fem' in str(r.pos_label)) or (sg.startswith('t') and pl.startswith('t'))
        sc, why = scope(sg, pl, r.plural)
        a = annotate(sg, pl, fem) if sc != 'out' else dict(sg_theme=None, pl_theme=None, suffix=None, pattern=None, change=None, flag='')
        flags = [a['flag']] if a['flag'] else []
        if sg_alt or pl_alt: flags.append('variants: ' + ' / '.join(sg_alt + pl_alt))
        if e1 != e2: flags.append('emphasis marked on only one form')
        rows.append(dict(adnor_row=i, pdf_page=r.pdf_page, headword=r.headword, sg=sg, pl=pl,
                         fem_plural=clean(r.fem_plural)[0], gender='F' if fem else 'M', emphatic=bool(e1 or e2),
                         gloss=r.gloss, pos=r.pos_label, scope=sc, scope_reason=why,
                         sg_theme=a['sg_theme'], pl_theme=a['pl_theme'], suffix=a['suffix'],
                         pattern=a['pattern'], change=a['change'], flag='; '.join(f for f in flags if f),
                         adnor_note=r.note))
    out = pd.DataFrame(rows)
    out['decision_source'] = 'rule (annotate.py)'
    for r, m in MANUAL.items():
        i = out.index[out.adnor_row == r]
        assert len(i) == 1, r
        for k in ('pattern', 'change', 'scope'):
            if k in m: out.loc[i, k] = m[k]
        out.loc[i, 'decision_source'] = 'decision on the row: ' + m['why']
    out.loc[(out.scope == 'in') & (out.pattern == 'Unchanged'), 'scope'] = 'out'
    out.to_csv(ADNOR_ANNOTATED, index=False)
    print(len(out), 'entries with a plural'); print(out.scope.value_counts().to_dict())
    print(out[out.scope != 'out'].pattern.value_counts(dropna=False).to_dict())
    print((out.flag != '').sum(), 'rows flagged')
