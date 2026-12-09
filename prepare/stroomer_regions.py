"""Regions of the nouns of Stroomer's dictionary (Section 5.3 of the paper).

Each entry of the dictionary cites its sources: places, tribes, authors and sigla. The places are assigned to four
regions (AA Anti-Atlas, SP Souss plain, WHA western High Atlas, EHA eastern High Atlas) by data/stroomer_place_map.csv.
A noun is tied to a region if its entry cites a single source and that source is located in one region.
Steps: (1) split the dictionary PDF into entries (pages 41-3010, pdftotext); (2) find the entry of each noun of the
list; (3) read the citations of the entry; (4) assign regions; (5) write work/varieties.csv, which also records the
source of each database noun and the pooled source of Adnor's dictionary.
Inputs: external/stroomer/stroomer.pdf and external/stroomer/stroomer_raw.xlsx (not distributed; see README),
work/stroomer_annotated.csv (prepare_stroomer.py), work/database_clean.csv, data/adnor/adnor_annotated.csv.
"""
import sys, re, pickle, subprocess, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import pandas as pd
from paths import STROOMER_DIR, WORK, DATA, ADNOR_ANNOTATED, STROOMER_REGIONS
from data import load_nouns

PDF = STROOMER_DIR / 'stroomer.pdf'
ENTRIES = WORK / 'stroomer_entries.pkl'
SIG = {'ASP', 'BB', 'CO', 'DO', 'DT', 'DV', 'EB', 'EM', 'GP', 'HH', 'J', 'L', 'M', 'SG'}


def extract_entries(first=41, last=3010):
    start = re.compile(r'^([^\s‖«\[\]()]+(?: [^\s‖«\[\]]+){0,3})((?:(?!‖)[^«\[]){0,160})‖')
    entries = []; cur = None
    for p in range(first, last + 1):
        t = subprocess.run(['pdftotext', '-f', str(p), '-l', str(p), str(PDF), '-'], capture_output=True, text=True).stdout
        for line in t.split('\n'):
            s = line.strip()
            if not s or re.fullmatch(r'\d+|[A-Za-zʕġḥṛṣṭẓḍčǧ]{1,2}', s): continue
            m = start.match(s)
            if m:
                cur = dict(page=p, head=s[:m.end()], body=s[m.end():]); entries.append(cur)
            elif cur: cur['body'] += ' ' + s
    pickle.dump(entries, open(ENTRIES, 'wb'))
    return entries


def match_entries(E):
    bypage = collections.defaultdict(list)
    for i, e in enumerate(E): bypage[e['page']].append(i)
    d = pd.read_csv(WORK / 'stroomer_annotated.csv')
    raw = pd.read_excel(STROOMER_DIR / 'stroomer_raw.xlsx', sheet_name='Nouns')[['noun_id', 'singular', 'plural']]
    d = d.merge(raw, on='noun_id')
    def norm(s): return re.sub(r'[‑\-‑ ]', '', str(s))
    used = set(); rows = []
    for r in d.itertuples():
        cand = [i for p in (r.pdf_page, r.pdf_page - 1, r.pdf_page + 1) for i in bypage.get(p, [])]
        hit = None
        for i in cand:
            h = E[i]['head']; w = h.split()[0].rstrip(',')
            if norm(w) == norm(r.singular) and 'pl' in h and i not in used:
                hit = i; break
        if hit is None:
            for i in cand:
                if norm(E[i]['head'].split()[0].rstrip(',')) == norm(r.singular) and i not in used: hit = i; break
        if hit is not None: used.add(hit)
        rows.append((r.noun_id, hit))
    return pd.DataFrame(rows, columns=['noun_id', 'entry'])


def cites(e):
    out = []
    for b in re.findall(r'\[([^\[\]]{1,200})\]', e['head'] + ' ' + e['body']):
        for part in re.split(r';', b):
            p = part.strip()
            if not p or p in ('‑', '-'): continue
            mm = re.match(r'^([①②③ ]+)(?::\s*(.+))?$', p)
            if mm: out.append(('roux', (mm.group(2) or '').strip())); continue
            if '/' in p:
                place, src = p.split('/', 1); out.append(('place', place.strip() + ' | ' + src.strip())); continue
            mm = re.match(r'^([A-Z][A-Za-z]{0,3})\b', p)
            if mm and mm.group(1) in SIG: out.append(('siglum', mm.group(1))); continue
            out.append(('source', re.sub(r'[\s:,]*[\d].*$', '', p).strip()))
    return out


def assign(E, noun_entry):
    M = pd.read_csv(DATA / 'stroomer_place_map.csv'); MAP = {(r.kind, r.key): r.region for r in M.itertuples()}
    d = pd.read_csv(WORK / 'stroomer_annotated.csv').merge(noun_entry, on='noun_id')
    def region(kind, v):
        if kind == 'place':
            place = v.split(' | ')[0]
            for p in re.split(r',\s*', place) if place not in [k for (kk, k) in MAP if kk == 'place'] else [place]:
                r = MAP.get(('place', p))
                if r: yield p, r
                else: yield p, 'UNMAPPED'
        elif kind == 'roux':
            if not v: yield 'Roux (no place)', 'GEN'; return
            for p in re.split(r',\s*', re.sub(r'\s*\(.*', '', v.split('/')[0]).strip()):
                yield p, MAP.get(('place', p), 'UNMAPPED')
        elif kind == 'siglum': yield v, MAP.get(('siglum', v), 'GEN')
        else:
            a = v.strip()
            if a in ('Ašt', 'Lax', 'Igd', 'Br', 'Imsf', 'Seml'): yield a, MAP.get(('place', a), 'UNMAPPED'); return
            yield a, MAP.get(('author', a), 'GEN(author)')
    rows = []
    for r in d.itertuples():
        if pd.isna(r.entry): rows.append(dict(noun_id=r.noun_id, matched=False)); continue
        cs = cites(E[int(r.entry)]); regs = collections.Counter(); tribes = set()
        for k, v in cs:
            for t, g in region(k, v):
                for gg in g.split('|'): regs[gg] += 1
                if g not in ('GEN', 'GEN(author)', 'EXCL', 'UNMAPPED', '?'): tribes.add(t)
        loc = {g: n for g, n in regs.items() if g in ('AA', 'SP', 'WHA', 'EHA')}
        dest = sum(1 for k, v in cs if k == 'siglum' and v in ('DV', 'DT'))
        # regions from evidence other than Destaing (DV/DT pool Aksimen and Ida Usemlal)
        regs2 = collections.Counter()
        for k, v in cs:
            if k == 'siglum' and v in ('DV', 'DT'): continue
            for t, g in region(k, v): regs2[g] += 1
        loc2 = sorted(g for g in regs2 if g in ('AA', 'SP', 'WHA', 'EHA', 'SP|WHA'))
        rows.append(dict(noun_id=r.noun_id, matched=True, n_citations=len(cs),
            regions=';'.join(sorted(loc)), region_counts=';'.join(f'{g}:{n}' for g, n in sorted(loc.items())),
            tribes=';'.join(sorted(tribes)), sole_region=(list(loc)[0] if len(loc) == 1 else ('' if not loc else 'MULTI')),
            has_unmapped=regs['UNMAPPED'] + regs['?'] > 0, n_destaing=dest,
            region_excl_destaing=(loc2[0] if len(loc2) == 1 else ('MULTI' if loc2 else ('DESTAING_ONLY' if dest else 'NONE')))))
    V = pd.DataFrame(rows)
    return d.merge(V, on='noun_id')


def build_table(s):
    n = load_nouns().reset_index(); src = n.recordDataSource.fillna('none')
    reg = {'Jebbour 1996': 'AA', 'Boukous 1977': 'MIXED', '2022 Input': 'UNKNOWN', 'none': 'UNKNOWN'}
    trib = {'Jebbour 1996': 'Tiznit', 'Boukous 1977': 'Boukous 1977 texts: Igdmiwn, Laxsass, Ayt Baamran, Achtouken, Bou Izakarn, Aoulouz', '2022 Input': '', 'none': ''}
    ev = {'Jebbour 1996': "Jebbour 1996 title 'tachelhit de Tiznit'; author's own parler", 'Boukous 1977': "Stroomer 2025 bibliography: texts of six tribes; text of each noun unknown", '2022 Input': 'no source recorded', 'none': 'no source recorded'}
    db = pd.DataFrame(dict(list='database', noun_id=n.recordID, singular=n.word1MSF, plural=n.word3MPF, source=src, tribes=src.map(trib), region=src.map(reg), plural_tied_to_variety=src.eq('Jebbour 1996'), evidence=src.map(ev), in_scope=True))
    a = pd.read_csv(ADNOR_ANNOTATED)
    ad = pd.DataFrame(dict(list='adnor', noun_id='A' + a.adnor_row.astype(str), singular=a.sg, plural=a.pl, source='Adnor (2004 thesis)', tribes='Ihahan; Ida Wtanane; Achtouken; Imntagn; Ammln (pooled)', region='ADNOR_POOL', plural_tied_to_variety=False, evidence='Adnor pp. 23-24 (printed): five tribes; no tag per entry', in_scope=a.scope.eq('in')))
    rg = s.apply(lambda r: r.region_excl_destaing if r.matched else 'UNMATCHED', axis=1)
    st = pd.DataFrame(dict(list='stroomer', noun_id=s.noun_id, singular=s.sg, plural=s.pl, source='Stroomer 2025', tribes=s.tribes.fillna(''), region=rg,
      plural_tied_to_variety=(s.n_sources == 1) & rg.isin(['AA', 'SP', 'WHA', 'EHA']), evidence='citations: ' + s.region_counts.fillna('') + '; Destaing cites: ' + s.n_destaing.fillna(0).astype(int).astype(str),
      in_scope=s.scope.eq('in'), n_sources=s.n_sources, souss_tier=s.souss_tier))
    V = pd.concat([db, ad, st], ignore_index=True); V.to_csv(STROOMER_REGIONS, index=False)
    return V


if __name__ == '__main__':
    E = pickle.load(open(ENTRIES, 'rb')) if ENTRIES.exists() and '--reuse' in sys.argv else extract_entries()
    s = assign(E, match_entries(E))
    V = build_table(s)
    t = V[(V.list == 'stroomer') & V.plural_tied_to_variety & V.in_scope]
    print(t.region.value_counts())
