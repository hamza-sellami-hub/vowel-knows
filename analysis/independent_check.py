"""A second implementation of template match, written from the written specification alone without the code of
lib/, applied to Test 5 (three-way task, all 1,047 nouns, 10-fold, seed 42). Its table and p-value must equal
those of analysis/test5_mixed.py (template match on the vocalized template).
Output: results/independent_check.json.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
from paths import DATABASE_CLEAN, DATA, RESULTS
from collections import Counter
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

VOWELS = set("aiu")

def segs(theme):
    out = []
    for ch in theme:
        if ch == "ʷ" and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out

def vocalised(t): return "".join(s if s in VOWELS else "C" for s in segs(t))
def abstract(t):  return "".join("V" if s in VOWELS else "C" for s in segs(t))
def melody(t):
    m = "".join(s for s in segs(t) if s in VOWELS)
    return m if m else "∅"
KEYS = {"vocalised": vocalised, "abstractCV": abstract, "melody": melody}

def fit_predict(tr_keys, tr_y, te_keys):
    glob = Counter(tr_y)
    # global ranking: frequency desc, then label alphabetical (spec silent on global ties)
    rank = lambda lab: (-glob[lab], lab)
    default = min(glob, key=rank)
    by = {}
    for k, l in zip(tr_keys, tr_y):
        by.setdefault(k, Counter())[l] += 1
    preds = []
    for k in te_keys:
        if k not in by:
            preds.append(default); continue
        c = by[k]; top = max(c.values())
        preds.append(min((l for l in c if c[l] == top), key=rank))
    return np.array(preds, dtype=object)

def cv_predict(keys, y):
    keys = np.asarray(keys, dtype=object); y = np.asarray(y, dtype=object)
    oof = np.empty(len(y), dtype=object)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    for tr, te in skf.split(np.zeros((len(y), 1)), y):
        oof[te] = fit_predict(keys[tr], y[tr], keys[te])
    return oof

def mf1(y, p): return float(f1_score(list(y), list(p), average="macro"))

R = {}
A = pd.read_csv(DATABASE_CLEAN)
A = A[A.in_scope_A == True].sort_values("recordID", kind="stable").reset_index(drop=True)
assert len(A) == 1047
TH, PAT = "analysisSingularTheme", "analysisPluralPattern"

y = A[PAT].values; p = cv_predict(A[TH].map(vocalised).values, y)
pred = pd.Series(p, index=A.recordID.values)
H = pd.read_csv(DATA / "mixed_types.csv")
H = H[H.final_type.isin(["A+-n", "-an"])]
assert H.recordID.isin(A.recordID).all()
pi = pred.loc[H.recordID.values].values == "Internal"; an = (H.final_type == "A+-n").values
tab = [[int((pi & an).sum()), int((~pi & an).sum())], [int((pi & ~an).sum()), int((~pi & ~an).sum())]]
R["test5_template_match"] = {"n_Aplus_n": int(an.sum()), "n_an": int((~an).sum()),
              "Aplus_n_predInternal": tab[0][0], "Aplus_n_predNotInternal": tab[0][1],
              "an_predInternal": tab[1][0], "an_predNotInternal": tab[1][1],
              "fisher_p_greater": float(fisher_exact(tab, alternative="greater")[1]),
              "odds_ratio": float(fisher_exact(tab, alternative="greater")[0]),
              "macroF1_all1047": mf1(y, p), "accuracy_all1047": float((p == y).mean())}
main = json.load(open(RESULTS / "test5_mixed.json"))["results"]["TM-voc"]
R["agrees_with_test5_mixed"] = bool(main["table"] == tab and abs(main["p_one_sided"] - R["test5_template_match"]["fisher_p_greater"]) < 1e-12)
json.dump(R, open(RESULTS / "independent_check.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(R, indent=2, ensure_ascii=False))
