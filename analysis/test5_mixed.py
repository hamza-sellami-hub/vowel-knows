"""Test 5 (Section 7 and Supplement S2): Mixed plurals whose a is the internal a of the Internal plurals followed by
-n (type "A+-n") are predicted to be Internal more often than Mixed plurals in -an (type "-an").
The two types were assigned to the database's Mixed nouns before any prediction was computed (data/mixed_types.csv:
rule_type from the feminine plural and the stem, author_type where the author decided; final_type is used).
Common settings: all 1,047 nouns, the database's own class labels, three-way task; 10-fold cross-validation
stratified by the label, seed 42; out-of-fold predictions. Two models: template match on the vocalized template
(training-majority fallback) and the feature model of Alderete & Sellami (2026) (logistic regression C = 1, L2,
lbfgs, balanced class weights; morphological and prosodic features plus edge n-grams). For each model, a one-sided
Fisher exact test at alpha .05. Supported if both models are significant, not supported if neither, inconclusive
otherwise. Odds ratio with Woolf interval (0.5 added to every cell if a cell is 0).
Secondary (not decisive): nouns with Ablaut + Final A excluded; share predicted External; the feature model without
the R-augment features.
Output: results/test5_mixed.json.
"""
import sys, json, hashlib, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, norm
from sklearn.linear_model import LogisticRegression
from data import load_nouns, folds, lrmp_features
from levels import vocalised
from models import TemplateMatch
from paths import DATA, RESULTS

ALPHA = 0.05


def oof_tm(keys, y, fs):
    pred = pd.Series(index=y.index, dtype=object); fb = pd.Series(False, index=y.index)
    for tr, te in fs:
        m = TemplateMatch(fallback='global', tie='global').fit(list(keys.iloc[tr]), list(y.iloc[tr]))
        p, f = m.predict(list(keys.iloc[te]))
        pred.iloc[te] = p; fb.iloc[te] = f
    return pred, fb


def oof_lr(X, y, fs):
    pred = pd.Series(index=y.index, dtype=object)
    for tr, te in fs:
        m = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000,
                               class_weight='balanced', random_state=42)
        m.fit(X.iloc[tr], y.iloc[tr]); pred.iloc[te] = m.predict(X.iloc[te])
    return pred


def odds_ratio(a, b, c, d):
    """2x2 [[a, b], [c, d]]; Woolf CI, Haldane +0.5 when any cell is 0."""
    if 0 in (a, b, c, d):
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    lor = math.log(a * d / (b * c)); se = math.sqrt(1/a + 1/b + 1/c + 1/d); z = norm.ppf(.975)
    return math.exp(lor), (math.exp(lor - z * se), math.exp(lor + z * se))


def test(event, group):
    """One-sided Fisher: is the event (predicted Internal) more frequent in group == True?"""
    a = int((event & group).sum()); b = int((~event & group).sum())
    c = int((event & ~group).sum()); d = int((~event & ~group).sum())
    p = fisher_exact([[a, b], [c, d]], alternative='greater')[1]
    orr, ci = odds_ratio(a, b, c, d)
    return dict(table=[[a, b], [c, d]], rate_group=a / (a + b), rate_rest=c / (c + d),
                p_one_sided=p, significant=bool(p < ALPHA), odds_ratio=orr, or_95ci=list(ci))


def verdict(results):
    sig = [r['significant'] for r in results.values()]
    return 'supported' if all(sig) else ('not supported' if not any(sig) else 'inconclusive')


def main():
    T = pd.read_csv(DATA / 'mixed_types.csv')
    S = load_nouns()
    y = S.analysisPluralPattern
    fs = folds(y)
    tm_pred, tm_fb = oof_tm(S.analysisSingularTheme.map(vocalised), y, fs)
    lr_pred = oof_lr(lrmp_features(S), y, fs)
    lr_rob = oof_lr(lrmp_features(S, drop=('m_r_aug',)), y, fs)
    assert T.recordID.is_unique and T.recordID.isin(S.index).all()
    assert (S.loc[T.recordID, 'analysisPluralPattern'] == 'Mixed').all()
    T = T[T.final_type.isin(['A+-n', '-an'])].set_index('recordID')
    an = (T.final_type == 'A+-n')
    res = {k: test((p.loc[T.index] == 'Internal'), an) for k, p in (('TM-voc', tm_pred), ('LR-MP', lr_pred))}
    keep = T.change != 'Ablaut + Final A'
    excl = {k: test((p.loc[T.index[keep]] == 'Internal'), an[keep]) for k, p in (('TM-voc', tm_pred), ('LR-MP', lr_pred))}
    secondary = {}
    for k, p in (('TM-voc', tm_pred), ('LR-MP', lr_pred)):
        ext = (p.loc[T.index] == 'External')
        a, b, c, d = int((ext & an).sum()), int((~ext & an).sum()), int((ext & ~an).sum()), int((~ext & ~an).sum())
        secondary[k] = dict(share_External_A_n=a / (a + b), share_External_an=c / (c + d),
                            p_two_sided=fisher_exact([[a, b], [c, d]])[1])
    out = dict(hypothesis='Test 5: A+-n Mixed nouns are predicted Internal more often than -an Mixed nouns',
               n_A_n=int(an.sum()), n_an=int((~an).sum()), results=res, verdict=verdict(res),
               secondary_predicted_External=dict(results=secondary, decisive=False),
               sensitivity_AblautFinalA_excluded=dict(n_A_n=int(an[keep].sum()), n_an=int((~an[keep]).sum()),
                                                      results=excl, verdict=verdict(excl), decisive=False),
               robustness_LR_MP_without_r_aug=dict(result=test((lr_rob.loc[T.index] == 'Internal'), an), decisive=False),
               nouns=pd.DataFrame({'type': T.final_type, 'tm_pred': tm_pred.loc[T.index],
                                   'lr_pred': lr_pred.loc[T.index]}).reset_index().to_dict('records'))
    json.dump(out, open(RESULTS / 'test5_mixed.json', 'w'), indent=1, default=str, ensure_ascii=False)
    return out


if __name__ == '__main__':
    r = main()
    print(r['hypothesis']); print('verdict:', r['verdict'])
    for k, v in r['results'].items():
        print(f"  {k}: rate {v['rate_group']:.3f} vs {v['rate_rest']:.3f}, p = {v['p_one_sided']:.4f}")
