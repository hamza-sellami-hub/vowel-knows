"""The two decisions: labels, out-of-sample log-losses, the uncertainty coefficient U, and the bootstrap for H1 and H2.
Decisions (main coding by default):
  a        suffix (External or Mixed) against none (Internal)
  b        changed (Internal or Mixed) against unchanged (External)
  b_prime  among suffixed plurals: Mixed against External
  rev      among changed plurals: Mixed against Internal
"""
import sys
import numpy as np, pandas as pd
import core                                  # registers edge2-4 in LEVELS; db(), stroomer(), adnor()
from levels import keys, last_vowel
from models import TemplateMatch

DECISIONS = ('a', 'b', 'b_prime', 'rev')


def add_decisions(T, coding='main'):
    """Add the decision labels to a frame with type_<coding>. Undefined cells are NaN."""
    t = T['type_' + coding]
    assert set(t.unique()) <= {'External', 'Internal', 'Mixed'}, set(t.unique())
    T = T.copy()
    T['a'] = np.where(t == 'Internal', 'none', 'suffix')
    T['b'] = np.where(t == 'External', 'unchanged', 'changed')
    T['b_prime'] = pd.Series(np.where(t == 'Mixed', 'changed', 'unchanged'), index=T.index).where(t != 'Internal')
    T['rev'] = pd.Series(np.where(t == 'Mixed', 'suffix', 'none'), index=T.index).where(t != 'External')
    # Mixed = suffix and changed; nothing is neither
    assert ((t == 'Mixed') == ((T.a == 'suffix') & (T.b == 'changed'))).all()
    assert not ((T.a == 'none') & (T.b == 'unchanged')).any()
    T['lv'] = T.analysisSingularTheme.map(last_vowel)
    return T


def loglosses(ktr, ytr, kte, yte, alpha=1.0):
    """Per-test-noun log-loss (bits) of the key-conditional model and of the prior-only model.
    Counts per key from the training nouns, smoothed toward the training prior with weight alpha (as core.cv_proba_xent)."""
    ytr = np.asarray(ytr, dtype=object); yte = np.asarray(yte, dtype=object)
    labs = sorted(set(ytr) | set(yte)); li = {l: i for i, l in enumerate(labs)}; L = len(labs)
    ytr_i = np.array([li[v] for v in ytr]); yte_i = np.array([li[v] for v in yte])
    prior = np.bincount(ytr_i, minlength=L).astype(float) + 1e-9; prior /= prior.sum()
    cnt = {}
    for k, y in zip(map(str, ktr), ytr_i):
        cnt.setdefault(k, np.zeros(L))[y] += 1
    lk = np.empty(len(yte)); lp = np.empty(len(yte))
    for j, (k, y) in enumerate(zip(map(str, kte), yte_i)):
        c = cnt.get(k, np.zeros(L)); q = (c + alpha * prior) / (c.sum() + alpha)
        lk[j] = -np.log2(q[y]); lp[j] = -np.log2(prior[y])
    return lk, lp


def U(lk, lp, idx=None):
    if idx is not None:
        lk, lp = lk[idx], lp[idx]
    return 1 - lk.sum() / lp.sum()


def oos_losses(S, Z, decision, level, subset=None):
    """Train on S, test on Z for one decision and level. subset(T) -> boolean mask applied to both sides
    (after dropping nouns where the decision is undefined). Returns (losses_key, losses_prior, test index)."""
    Str = S[S[decision].notna()]; Zte = Z[Z[decision].notna()]
    if subset is not None:
        Str = Str[subset(Str)]; Zte = Zte[subset(Zte)]
    lk, lp = loglosses(keys(Str, level).values, Str[decision].values, keys(Zte, level).values, Zte[decision].values)
    return lk, lp, Zte.index


def iu(T):
    return T.lv.isin(['i', 'u'])


def check_bprime_subset(T):
    """Check C-subset: the b' test set must contain only suffixed i/u stems."""
    assert T.b_prime.notna().all() and (T.a == 'suffix').all(), 'b-prime set contains unsuffixed nouns'
    assert T.lv.isin(['i', 'u']).all(), 'b-prime set contains themes whose last vowel is not i or u'


def h_quantities(S, Z):
    """Per-noun losses for H1 and H2, positioned on the rows of Z (NaN where a quantity does not apply)."""
    n = len(Z); pos = pd.Series(np.arange(n), index=Z.index)
    out = {}
    for name, dec, lvl, sub in (('a_last_vowel', 'a', 'last_vowel', None), ('a_vocalised', 'a', 'vocalised', None),
                                ('bp_vocalised', 'b_prime', 'vocalised', iu)):
        lk, lp, idx = oos_losses(S, Z, dec, lvl, sub)
        if dec == 'b_prime':
            check_bprime_subset(Z.loc[idx])
        K = np.full(n, np.nan); P = np.full(n, np.nan)
        K[pos[idx].values] = lk; P[pos[idx].values] = lp
        out[name] = (K, P)
    return out


def u_weighted(K, P, w):
    m = ~np.isnan(K)
    return 1 - (w[m] * K[m]).sum() / (w[m] * P[m]).sum()


def bootstrap_h(Q, n, B=2000, seed=20261208, level=0.975):
    """H1 ratio U_lv(a)/U_voc(a) and H2 difference U_voc(a) - U_voc(b') over B resamples of the test nouns."""
    rng = np.random.default_rng(seed)
    one = np.ones(n)
    point = {k: u_weighted(*Q[k], one) for k in Q}
    R, D, Ua = [], [], []
    for _ in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        u = {k: u_weighted(*Q[k], w) for k in Q}
        R.append(u['a_last_vowel'] / u['a_vocalised']); D.append(u['a_vocalised'] - u['bp_vocalised']); Ua.append(u['a_vocalised'])
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    q = lambda x: [float(np.quantile(x, lo)), float(np.quantile(x, hi))]
    return dict(point=point, ratio=point['a_last_vowel'] / point['a_vocalised'], ratio_ci=q(R),
                diff=point['a_vocalised'] - point['bp_vocalised'], diff_ci=q(D), U_a_vocalised_ci=q(Ua), B=B, seed=seed, level=level)
