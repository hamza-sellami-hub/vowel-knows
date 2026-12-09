"""Cleaning of the database of Alderete et al. (2025) for this study (Section 3.1 of the paper).

Input: data/tash_nouns.csv of the database repository (external/predicting-tashlhiyt-plural, commit dcf8d545).
Output: work/database_clean.csv and data/database_changes.csv (every change, with its reason).
Step 1 makes mechanical changes only (label order, two typing errors, merging of duplicate records, flags,
scope); steps 2-4 apply the author's decisions on the items that need a speaker's judgment.
The output must have the SHA-256 recorded in lib/data.py.
"""
import sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import pandas as pd
from paths import DATABASE_RAW, DATABASE_CLEAN, WORK, DATA
from data import DATA_SHA256


def step1():
    import re
    import numpy as np
    df = pd.read_csv(DATABASE_RAW)
    P = df[df.analysisPluralPattern.isin(['External', 'Internal', 'Mixed'])].copy()
    log, review = [], []
    def change(rid, field, old, new, why): log.append(dict(recordID=rid, field=field, old=old, new=new, reason=why))

    # 1. normalise internal-change labels (order and whitespace only)
    def norm(s):
        if not isinstance(s, str) or not s.strip(): return ''
        return ' + '.join(sorted(x.strip() for x in s.replace('\r', '').split('\n') if x.strip()))
    for i, r in P.iterrows():
        n = norm(r.analysisInternalChanges)
        if isinstance(r.analysisInternalChanges, str) and n != r.analysisInternalChanges.replace('\n', ' + '):
            change(r.recordID, 'internal_changes', r.analysisInternalChanges.replace('\n', ' + '), n, 'label order normalised')
        P.at[i, 'internal_changes'] = n

    # 2. typo fixes supported by the full paradigm (word3MPF)
    fix = {569: ('analysisPluralTheme', 'xnwa', 'χnwa', 'x typed for χ; paradigm has iχnwan'),
           994: ('analysisPluralTheme', np.nan, 'buzzig', 'missing plural theme; paradigm has ibuzzign (External, theme = stem)')}
    for rid, (f, old, new, why) in fix.items():
        i = P.index[P.recordID == rid][0]; change(rid, f, P.at[i, f], new, why); P.at[i, f] = new

    # 3. items for review (speaker judgment)
    def add(rid, issue, proposal):
        r = P[P.recordID == rid].iloc[0]
        review.append(dict(recordID=rid, singular=r.word1MSF, plural=r.word3MPF, sg_theme=r.analysisSingularTheme,
                           pl_theme=r.analysisPluralTheme, pattern=r.analysisPluralPattern, internal_changes=r.internal_changes,
                           gloss=r.lexiconGlossEnglish, source=r.recordDataSource, issue=issue, proposal=proposal))
    add(420, 'Plural theme holds two variants ("msruj/aj")', 'Plural theme msraj (paradigm imsraj); record msruj as a secondary plural only if accepted')
    add(973, 'No plural theme and no paradigm', 'Exclude from the modelling set unless the plural can be supplied')
    for rid, prop in [(115, 'Inserts i, not a: relabel (Insert V?) or exclude'),
                      (255, 'ħlajs -> ħljas reorders j and a, no insertion: relabel (Metathesis?) or exclude'),
                      (2145, 'lulli -> lulluj adds a glide: relabel as Final Vw?')]:
        add(rid, 'Medial A label but no a is inserted', prop)

    # 4. duplicates: identical sg/pl/pattern are merged (kept: lowest recordID); conflicting ones go to review
    dups = P[P.duplicated('analysisSingularTheme', keep=False)]
    merged = []
    for th, g in dups.groupby('analysisSingularTheme'):
        if g.analysisPluralTheme.nunique(dropna=False) == 1 and g.analysisPluralPattern.nunique() == 1 and g.internal_changes.nunique() == 1:
            keep = g.recordID.min()
            for rid in g.recordID:
                if rid != keep: merged.append(rid); change(rid, 'row', 'present', f'merged into {keep}', f'duplicate of {keep} (same singular, plural and pattern)')
        else:
            for rid in g.recordID: add(rid, f'Same singular as record(s) {sorted(set(g.recordID) - {rid})} but a different plural or pattern', 'Keep one entry (which?) or keep both as variants of one noun')

    # 5. flags (no change to the data)
    TOK = re.compile(r'.ʷ?'); V = set('aiu')
    cons = lambda s: [t for t in TOK.findall(s) if t not in V and t != '!'] if isinstance(s, str) else []
    base = lambda c: [t.rstrip('ʷ') for t in c]
    P['flag_labialization'] = P.apply(lambda r: cons(r.analysisSingularTheme) != cons(r.analysisPluralTheme)[:len(cons(r.analysisSingularTheme))]
                                      and base(cons(r.analysisSingularTheme)) == base(cons(r.analysisPluralTheme))[:len(cons(r.analysisSingularTheme))], axis=1)
    P['flag_bang'] = P.analysisSingularTheme.str.contains('!', na=False)
    P['has_variant_plural'] = P.analysisPluralThemeSecondary.notna()

    # 6. scope (option 1): native + Arabic-assimilated; everything else set aside, not deleted
    P['in_scope_A'] = P.lexiconLoanwordSource.isin(['Native', 'Arabic-Assimilated']) & ~P.recordID.isin(merged) & (P.recordID != 973)
    P.to_csv(WORK / 'clean_step1.csv', index=False)
    pd.DataFrame(log).to_csv(WORK / 'changes_step1.csv', index=False); pd.DataFrame(review).to_csv(WORK / 'review_items.csv', index=False)
    S = P[P.in_scope_A]
    print('rows', len(P), '| merged duplicates', len(merged), '| in scope A', len(S), '| review items', len(review), '| logged changes', len(log))
    print('scope A by pattern:', S.analysisPluralPattern.value_counts().to_dict())
    print('scope A internal changes:', S[S.internal_changes != ''].internal_changes.value_counts().to_dict())
    print('scope A by source:', S.recordDataSource.value_counts(dropna=False).to_dict())
    print('flags in scope: labialization', S.flag_labialization.sum(), '| ! marker', S.flag_bang.sum(), '| variant plurals', S.has_variant_plural.sum())


def _setter(P, log):
    def setv(rid, f, v, why):
        i = P.index[P.recordID == rid][0]; log.append(dict(recordID=rid, field=f, old=P.at[i, f], new=v, reason=why)); P.at[i, f] = v
    return setv


def step2():
    P = pd.read_csv(WORK / 'clean_step1.csv'); log = pd.read_csv(WORK / 'changes_step1.csv').to_dict('records')
    setv = _setter(P, log)
    H = 'author review'
    setv(115, 'word1MSF', 'aʃtibbiʃ', H + ': singular is aʃtibbiʃ'); setv(115, 'analysisSingularTheme', 'ʃtibbiʃ', H)
    setv(115, 'analysisPluralPattern', 'External', H + ': only -n is added'); setv(115, 'internal_changes', '', H)
    for rid in (255, 2145): setv(rid, 'in_scope_A', False, H + ': excluded')
    setv(420, 'analysisPluralTheme', 'msraj', H + ': only imsraj exists')
    setv(1059, 'analysisPluralPattern', 'No Plural', H + ': amazir manure is a mass noun with no plural'); setv(1059, 'in_scope_A', False, H)
    setv(973, 'lexiconGlossEnglish', 'tamaziʁt: free woman, Amazigh language (feminine noun)', H + ': separate feminine noun, not a duplicate of 1184; no plural data')
    setv(1123, 'analysisPluralThemeSecondary', 'ʁuraʃ', H + ': one noun with two plurals (secondary from record 1029)'); setv(1123, 'has_variant_plural', True, H)
    setv(1029, 'in_scope_A', False, H + ': merged into 1123')
    P.to_csv(WORK / 'clean_step2.csv', index=False); pd.DataFrame(log).to_csv(WORK / 'changes_step2.csv', index=False)


def step3():
    P = pd.read_csv(WORK / 'clean_step2.csv'); log = pd.read_csv(WORK / 'changes_step2.csv').to_dict('records')
    H = '"!" marks emphasis (pharyngealization) on the whole word'
    P['emphatic'] = P.analysisSingularTheme.str.contains('!', na=False)
    P['emphatic_plural'] = P.analysisPluralTheme.str.contains('!', na=False)
    for c in ['analysisSingularTheme', 'analysisPluralTheme', 'analysisPluralThemeSecondary']:
        m = P[c].str.contains('!', na=False)
        for i in P.index[m]: log.append(dict(recordID=P.at[i, 'recordID'], field=c, old=P.at[i, c], new=P.at[i, c].replace('!', ''), reason=H + '; moved to the emphatic column'))
        P[c] = P[c].str.replace('!', '', regex=False)
    P['source_type'] = P.recordDataSource.map({'Jebbour 1996': 'Jebbour 1996 (Tiznit)', 'Boukous 1977': 'Nine Tashlhiyt Texts (Boukous 1977)'}).fillna('other')
    # exploration set and held-back set (315 nouns, data/heldback_ids.txt)
    held = {int(x) for x in open(DATA / 'heldback_ids.txt').read().replace('\n', ',').split(',') if x.strip()}
    P['split_A'] = ['out_of_scope' if s != True else ('holdout' if r in held else 'explore') for r, s in zip(P.recordID, P.in_scope_A)]
    P.to_csv(WORK / 'clean_step3.csv', index=False); pd.DataFrame(log).to_csv(WORK / 'changes_step3.csv', index=False)


def step4():
    P = pd.read_csv(WORK / 'clean_step3.csv'); log = pd.read_csv(WORK / 'changes_step3.csv').to_dict('records')
    setv = _setter(P, log)
    setv(1794, 'analysisPluralTheme', 'mutal', 'coding error: the paradigm has imutal (theme amatul)')
    setv(1156, 'analysisPluralTheme', 'qʃba', 'coding error: Jebbour (1996) and speakers from Tiznit have iqʃban'); setv(1156, 'word3MPF', 'iqʃban', 'same')
    setv(975, 'analysisPluralTheme', 'stʁa', 'coding error: Jebbour (1996) has istʁan'); setv(975, 'word3MPF', 'istʁan', 'same')
    for rid, var, src in [(147, 'gadr', 'igadrn (author, Tiznit; Jebbour 1988: 226)'), (1553, 'dakl', 'tidakal (author, Tiznit)'),
                          (2168, 'ʒawwa', 'iʒawwan (author, Tiznit; Jebbour 1988: 229)'), (173, 'mddukʷal', 'imddukʷal (Jebbour 1988: 216)')]:
        setv(rid, 'analysisPluralThemeSecondary', var, 'variant recorded as a second plural: ' + src); setv(rid, 'has_variant_plural', True, 'same')
    P.to_csv(DATABASE_CLEAN, index=False); pd.DataFrame(log).to_csv(DATA / 'database_changes.csv', index=False)
    print('changes', len(log))


if __name__ == '__main__':
    step1(); step2(); step3(); step4()
    h = hashlib.sha256(open(DATABASE_CLEAN, 'rb').read()).hexdigest()
    print('database_clean.csv', 'matches the analyzed file' if h == DATA_SHA256 else 'DIFFERS from the analyzed file: ' + h)
    for f in ('clean_step1.csv', 'clean_step2.csv', 'clean_step3.csv', 'changes_step1.csv', 'changes_step2.csv', 'changes_step3.csv'):
        (WORK / f).unlink()
