"""Check of the implementation of template match and the GCM (lib/models.py) against the published results of
Nirheche (2026, Table 5 and Section 5.2), on his own data files (OSF, osf.io/tvgzy; put the folder "modeling" in
external/nirheche/). Pass: every model within 0.1 percentage points of the published accuracy.
Output: results/nirheche_check.csv.
"""
import sys, random, statistics, json
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
from models import TemplateMatch, GCM
from paths import NIRHECHE_DIR, RESULTS

D = NIRHECHE_DIR
COLS = ['singular', 'plural', 'singular_ipa', 'plural_ipa', 'singular_template', 'plural_template', 'category', 'plural_type']
PUBLISHED = {  # Nirheche (2026), Table 5 and section 5.2
    ('Baseline', False): 37.99, ('Root', False): 38.98, ('Abstract', False): 52.18, ('Vocalized', False): 62.43,
    ('Baseline', True): 53.79, ('Root', True): 53.84, ('Abstract', True): 65.52, ('Vocalized', True): 69.13,
    ('GCM s=0.3', True): 66.25,
}


def read(name):
    rows = []
    for line in open(D / name, encoding='utf-8'):
        line = line.strip()
        if line:
            rows.append(dict(zip(COLS, line.split('\t'))))
    return rows


def folds_like_his(rows, k=10, seed=42):
    """Same algorithm as his create_cross_validation_splits.py: strata by category_pluraltype,
    dealt round-robin after a seeded shuffle, then shuffled within folds."""
    random.seed(seed)
    strata = defaultdict(list)
    for i, r in enumerate(rows):
        strata[f"{r.get('category', 'unknown')}_{r.get('plural_type', 'unknown')}"].append(i)
    folds = [[] for _ in range(k)]
    for idx in strata.values():
        s = idx.copy(); random.shuffle(s)
        for pos, i in enumerate(s):
            folds[pos % k].append(i)
    for f in folds:
        random.shuffle(f)
    return folds


def pattern(r):
    return r['plural_type'] if r['plural_type'] in ('sound -in', 'sound -a', 'sound -at') else r['plural_template']


def correct(pred, r):
    if r['plural_type'].startswith('sound'):
        return any(pred.endswith(s) and r['plural_template'].endswith(s) for s in ('at', 'in', 'a'))
    return pred == r['plural_template']


def run(rows, folds, model_fn, use_cat):
    accs = []
    for k in range(len(folds)):
        te = folds[k]; tr = [i for j, f in enumerate(folds) if j != k for i in f]
        preds = model_fn([rows[i] for i in tr], [rows[i] for i in te], use_cat)
        accs.append(sum(correct(p, rows[i]) for p, i in zip(preds, te)) / len(te))
    return 100 * statistics.mean(accs)


def tm(train, test, use_cat, const_key=False):
    g = (lambda r: r['category']) if use_cat else (lambda r: None)
    key = (lambda r: '') if const_key else (lambda r: r['singular_template'])
    m = TemplateMatch(fallback='group' if use_cat else 'global', tie='first').fit(
        [key(r) for r in train], [pattern(r) for r in train], [g(r) for r in train])
    return m.predict([key(r) for r in test], [g(r) for r in test])[0]


def load_cost():
    lines = open(D / 'MA_Features.txt', encoding='utf-8').read().splitlines()
    feats = {l.split()[0]: l.split()[1:] for l in lines[1:] if l.strip()}
    def cost(a, b):
        fa, fb = feats[a], feats[b]
        shared = sum(x == y for x, y in zip(fa, fb))
        return 1 - shared / (len(fa) + len(fb) - shared)
    return cost


def gcm(train, test, use_cat, s=0.3):
    cost = load_cost()
    m = GCM(cost, s=s, fallback='group', tie='first').fit(
        [r['singular_template'] for r in train], [r['singular_ipa'].split() for r in train],
        [pattern(r) for r in train], [r['category'] for r in train])
    return [m.predict_one(r['singular_template'], r['singular_ipa'].split(), r['category'])[0] for r in test]


if __name__ == '__main__':
    voc, cv_, root = read('dataset.txt'), read('dataset_CV_sg.txt'), read('dataset_root.txt')
    folds = folds_like_his(voc)
    res = {}
    for cat in (False, True):
        res[('Baseline', cat)] = run(voc, folds, lambda a, b, c: tm(a, b, c, const_key=True), cat)
        for name, data in (('Root', root), ('Abstract', cv_), ('Vocalized', voc)):
            res[(name, cat)] = run(data, folds, tm, cat)
    res[('GCM s=0.3', True)] = run(voc, folds, gcm, True)
    out, ok = [], True
    for k, pub in PUBLISHED.items():
        diff = res[k] - pub; ok &= abs(diff) <= 0.1
        out.append(dict(model=k[0], category=k[1], ours=round(res[k], 2), published=pub, diff=round(diff, 2)))
        print(f'{k[0]:10s} +Cat={k[1]!s:5s} ours {res[k]:6.2f}  published {pub:6.2f}  diff {diff:+.2f}')
    import pandas as pd
    pd.DataFrame(out).to_csv(RESULTS / 'nirheche_check.csv', index=False)
    print('PASS' if ok else 'FAIL: not within 0.1 points')
