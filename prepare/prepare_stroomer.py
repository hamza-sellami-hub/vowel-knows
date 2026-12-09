"""The nouns of Stroomer's dictionary (Stroomer 2025): transcription of the database, scope, annotation with the
program used for Adnor's dictionary, and the sample of the paper (Section 3.2).

Input: external/stroomer/stroomer_raw.xlsx, the author's list of the nouns of the dictionary with their plurals
(not distributed: it reproduces the dictionary, whose publisher holds the rights; see README).
Rules: Souss tier only; for loans the plural decides; the list's own class labels are kept only as a cross-check.
Outputs: work/stroomer_annotated.csv (all entries) and work/stroomer_sample.csv (the nouns in scope, with
whether the singular is also in the database or in Adnor's dictionary; "new" = in neither).
This script prepares and labels the data; it makes no tabulation of plural class by any property of the singular."""
import sys, unicodedata, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import pandas as pd
from annotate import annotate
from paths import STROOMER_DIR, WORK, DATABASE_CLEAN, ADNOR_ANNOTATED, STROOMER_SAMPLE

RAW = STROOMER_DIR / 'stroomer_raw.xlsx'
SAMPLE_SHA256 = '1cecb6ce503fa3e5adab660dba3965f550ec4c6ace1ed4ec5cc60b7da1cc4254'
assert hashlib.sha256(open(RAW, 'rb').read()).hexdigest().startswith('f40a2265')
EMPH = {'ḍ': 'd', 'ṛ': 'r', 'ṭ': 't', 'ẓ': 'z', 'ṣ': 's', 'ḷ': 'l'}
MAP = {'š': 'ʃ', 'j': 'ʒ', 'y': 'j', 'ġ': 'ʁ', 'ḥ': 'ħ', 'x': 'χ'}

def conv(f):
    f = unicodedata.normalize('NFC', str(f).strip())
    emph = any(c in f for c in EMPH)
    out = ''.join(EMPH.get(c, c) for c in f)
    out = ''.join(MAP.get(c, c) for c in out)       # j -> ʒ before y -> j: single pass per character
    out = out.replace('e', '')                        # -en is -n
    return out, emph

def scope(sg, pl):
    """The rule used for Adnor's dictionary, with one correction (docs/deviations.md): a plural with any
    Berber prefix vowel (i-/u-/a-) is in, also when the singular begins with i-."""
    if ' ' in sg or ' ' in pl: return 'out', 'multi-word entry'
    if any(c in sg + pl for c in 'opv'): return 'out', 'foreign segment (o, p, v)'
    if pl.startswith('id'): return 'out', 'id- plural'
    if pl.startswith('ist'): return 'out', 'istt- plural'
    berber = pl[:1] in ('i', 'u', 'a') or (pl[:1] == 't' and pl[1:2] in ('i', 'u', 'a'))
    if not berber: return 'out', 'no Berber prefix (Arabic plural or adjective type)'
    if pl.endswith('at') and not pl.endswith('atin'): return 'out', 'Arabic plural'
    return 'in', 'Berber-made plural'

d = pd.read_excel(RAW, sheet_name='Nouns')
rows = []
for _, r in d.iterrows():
    base = dict(noun_id=r.noun_id, pdf_page=r.pdf_page, gender=r.gender, souss_tier=r.souss_tier, n_sources=r.n_sources,
                loan=r.loan, list_class=r.plural_class_auto, list_flags=r['flags'])
    if r.use_for_counts != 'Y': rows.append(dict(base, scope='out', scope_reason='list: ' + str(r.not_counted_because))); continue
    if r.souss_tier != 'SOUSS': rows.append(dict(base, scope='out', scope_reason='not Souss tier')); continue
    if not isinstance(r.plural, str) or not isinstance(r.singular, str): rows.append(dict(base, scope='out', scope_reason='no plural')); continue
    (sg, e1), (pl, e2) = conv(r.singular), conv(r.plural)
    sc, why = scope(sg, pl)
    fem = r.gender == 'F'
    a = annotate(sg, pl, fem) if sc == 'in' else dict(sg_theme=None, pl_theme=None, suffix=None, pattern=None, change=None, flag='')
    if sc == 'in' and a['pattern'] == 'Unchanged': sc, why = 'out', 'no overt plural change'
    if sc == 'in' and a['change'] == 'Suppletion': pass
    rows.append(dict(base, sg=sg, pl=pl, emphatic=bool(e1 or e2), scope=sc, scope_reason=why, **a))
out = pd.DataFrame(rows)
out.to_csv(WORK / 'stroomer_annotated.csv', index=False)
print(len(out), 'entries;', out.scope.value_counts().to_dict())
print(out[out.scope == 'out'].scope_reason.str.replace(r'duplicate of \S+', 'duplicate', regex=True).value_counts().to_dict())

# the sample: nouns in scope with a singular stem
out = pd.read_csv(WORK / 'stroomer_annotated.csv', keep_default_na=False, na_values=[''])
F = out[(out.scope == 'in') & out.sg_theme.notna()].copy()
P = pd.read_csv(DATABASE_CLEAN)
dbsg = set(P.word1MSF.dropna().str.replace('!', '')) | set(P.word5FSF.dropna().str.replace('!', ''))
F['in_db'] = F.sg.isin(dbsg)
F['in_adnor'] = F.sg.isin(set(pd.read_csv(ADNOR_ANNOTATED).sg))
F['new'] = ~F.in_db & ~F.in_adnor
F.to_csv(STROOMER_SAMPLE, index=False)
h = hashlib.sha256(open(STROOMER_SAMPLE, 'rb').read()).hexdigest()
print(len(F), 'nouns in scope;', int(F.new.sum()), 'new;', 'matches the analyzed sample' if h == SAMPLE_SHA256 else 'DIFFERS from the analyzed sample: ' + h)
