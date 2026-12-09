"""Shared functions: the three noun lists, the two codings, cross-validation of template match on a level,
the chance correction of Macro-F1, and the tests of association (Fisher, Mantel-Haenszel, logistic regression).

Codings (coding.py): MAIN (every -an plural Mixed) and ROBUST (an -an plural with a consonant-final singular stem
and an unchanged stem External); OLD = the database's own class labels. Tasks: '3-way' (External/Internal/Mixed)
and 'External' (External against the rest).
Template match is scored by Macro-F1 over 100 ten-fold stratified divisions (seeds 1000-1099). Because raw Macro-F1
rises with the number of distinct keys even without signal, levels are compared on Macro-F1 minus the level's mean
Macro-F1 with permuted labels (100 permutations). A level is the stable winner if it has the highest corrected score
among the five levels of Nirheche (2026) in at least 95 of the 100 divisions.
"""
import sys, os, json, hashlib, math
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, chi2
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from data import load_nouns
from levels import keys, last_vowel, tokens, VOWELS, LEVELS
from models import TemplateMatch
import coding as CF

from paths import RESULTS, ADNOR_ANNOTATED, STROOMER_SAMPLE
RES = str(RESULTS) + '/'
SEEDS = list(range(1000, 1100))
ORIG = ['consonant_count', 'abstract_cv', 'vocalised', 'melody', 'last_vowel']
EDGE = ['edge2', 'edge3', 'edge4']
first = lambda x: x.split(',')[0].split('/')[0].strip() if isinstance(x, str) else None


def edge(theme, k):
    t = ['#'] * max(0, k - len(tokens(theme))) + tokens(theme)
    return ''.join(x if x in VOWELS or x == '#' else 'C' for x in t[-k:])


for _k in (2, 3, 4):
    LEVELS[f'edge{_k}'] = (lambda k: (lambda r: edge(r['analysisSingularTheme'], k)))(_k)


# ---------- data ----------
def db():
    S = load_nouns().copy()
    S['word'] = [first(m) if isinstance(m, str) else first(f) for m, f in zip(S.word3MPF, S.word7FPF)]
    S['fem'] = S.word3MPF.isna()
    for v in ('main', 'robust'):
        S['type_' + v] = [CF.code(a, b, c, w, f, v) for a, b, c, w, f in
                          zip(S.analysisSingularTheme, S.analysisPluralTheme, S.analysisPluralPattern, S.word, S.fem)]
    S['type_old'] = S.analysisPluralPattern
    S['gender'] = S.analysisGender2Category.map({'Masculine': 'M', 'Feminine': 'F'})
    S['borrowed'] = S.lexiconLoanwordSource != 'Native'
    sgw = [first(m) if isinstance(m, str) else first(f) for m, f in zip(S.word1MSF, S.word5FSF)]
    S['whole_word'] = [str(w).replace('!', '') for w in sgw]
    return S


def ext(path, sgcol, plcol):
    Z = pd.read_csv(path, keep_default_na=False, na_values=[''])
    return Z


def stroomer():
    Z = pd.read_csv(STROOMER_SAMPLE, keep_default_na=False, na_values=[''])
    Z = Z[Z.new == True].copy()
    Z['analysisSingularTheme'] = Z.sg_theme.astype(str)
    for v in ('main', 'robust'):
        Z['type_' + v] = [CF.code(a, b, c, w, g == 'F', v) for a, b, c, w, g in zip(Z.sg_theme, Z.pl_theme, Z.pattern, Z.pl, Z.gender)]
    Z['borrowed'] = Z.loan.notna()
    return Z


def adnor(S):
    A = pd.read_csv(ADNOR_ANNOTATED)
    A = A[A.scope == 'in'].copy()
    dbsg = set(S.word1MSF.dropna().str.replace('!', '')) | set(S.word5FSF.dropna().str.replace('!', ''))
    A = A[~A.sg.isin(dbsg)].copy()
    A['analysisSingularTheme'] = A.sg_theme.astype(str)
    for v in ('main', 'robust'):
        A['type_' + v] = [CF.code(a, b, c, w, g == 'F', v) for a, b, c, w, g in zip(A.sg_theme, A.pl_theme, A.pattern, A.pl, A.gender)]
    return A


def target(T, coding, task):
    y = T['type_' + coding]
    return y if task == '3-way' else (y == 'External').map({True: 'External', False: 'other'})


# ---------- models ----------
def splits(y, seed, groups=None):
    z = np.zeros(len(y))
    if groups is None:
        return list(StratifiedKFold(10, shuffle=True, random_state=seed).split(z, y))
    return list(StratifiedGroupKFold(10, shuffle=True, random_state=seed).split(z, y, groups))


def cv_pred(k, y, sp):
    pred = np.empty(len(y), dtype=object)
    for tr, te in sp:
        pred[te] = TemplateMatch().fit(k[tr], y[tr]).predict(k[te])[0]
    return pred


def cv_proba_xent(k, y, sp, alpha=1.0):
    """Held-out cross-entropy (bits) of key-conditional and prior-only models (vectorised)."""
    labs = sorted(set(y)); li = {l: i for i, l in enumerate(labs)}
    yi = np.array([li[v] for v in y]); ks = {v: i for i, v in enumerate(sorted(set(map(str, k))))}
    ki = np.array([ks[str(v)] for v in k]); L, Kn = len(labs), len(ks)
    hk = hp = 0.0
    for tr, te in sp:
        prior = np.bincount(yi[tr], minlength=L).astype(float) + 1e-9; prior /= prior.sum()
        cnt = np.zeros((Kn, L)); np.add.at(cnt, (ki[tr], yi[tr]), 1)
        c = cnt[ki[te]]; q = (c + alpha * prior) / (c.sum(1, keepdims=True) + alpha)
        hk -= np.log2(q[np.arange(len(te)), yi[te]]).sum(); hp -= np.log2(prior[yi[te]]).sum()
    return hk / len(y), hp / len(y)


def macro(y, p):
    return f1_score(y, p, average='macro')


# ---------- comparison of levels on the database ----------
def level_runs(S, coding, task, levels, groups=None, keyframe=None, seeds=SEEDS, xent=False):
    y = target(S, coding, task).values
    kf = keyframe if keyframe is not None else S
    K = {L: keys(kf, L).values for L in levels}
    rows = []
    for s in seeds:
        sp = splits(y, s, groups)
        base = macro(y, cv_pred(np.zeros(len(y)), y, sp))
        r = dict(seed=s, baseline=base)
        for L in levels:
            p = cv_pred(K[L], y, sp); r[L] = macro(y, p)
            if xent:
                r[L + '_kappa'] = cohen_kappa_score(y, p)
                hk, hp = cv_proba_xent(K[L], y, sp); r[L + '_U'] = 1 - hk / hp
        rows.append(r)
    return pd.DataFrame(rows)


def chance(S, coding, task, levels, keyframe=None, groups=None, n=100):
    """Mean Macro-F1 of each level when the labels are permuted (permutation 5000+i, split seed 1000+i).
    Macro-F1 rises with the number of distinct keys even with no signal, so levels are compared on Macro-F1 minus chance."""
    y = target(S, coding, task).values
    kf = keyframe if keyframe is not None else S
    K = {L: keys(kf, L).values for L in levels}
    acc = {L: [] for L in ['baseline'] + levels}
    for i in range(n):
        yp = np.random.default_rng(5000 + i).permutation(y); sp = splits(yp, 1000 + i, groups)
        acc['baseline'].append(macro(yp, cv_pred(np.zeros(len(yp)), yp, sp)))
        for L in levels:
            acc[L].append(macro(yp, cv_pred(K[L], yp, sp)))
    out = {L: float(np.mean(v)) for L, v in acc.items()}
    out['_q95'] = {L: float(np.quantile(v, .95)) for L, v in acc.items()}
    out['_max'] = {L: float(np.max(v)) for L, v in acc.items()}
    return out


def summarise(R, levels, ch=None):
    """Raw Macro-F1 and, if ch is given, Macro-F1 minus chance. Winner and stability use the chance-corrected values."""
    out = {}
    C = R.copy()
    if ch is not None:
        for L in ['baseline'] + levels:
            C[L] = R[L] - ch[L]
    for L in ['baseline'] + levels:
        v = R[L]; c = C[L]
        out[L] = dict(raw_mean=round(v.mean(), 4), raw_sd=round(v.std(), 4), raw_min=round(v.min(), 4), raw_max=round(v.max(), 4),
                      chance=round(ch[L], 4) if ch else None, chance_q95=round(ch['_q95'][L], 4) if ch else None, corrected_mean=round(c.mean(), 4) if ch else None)
    win = C[levels].idxmax(axis=1).value_counts().to_dict()
    out['wins'] = {k: int(v) for k, v in win.items()}
    top = max(win, key=win.get)
    out['stable_winner'] = top if win[top] >= 0.95 * len(R) else None
    # permutation test: observed mean Macro-F1 above the 95th percentile of the permuted values
    # conservative: observed mean above the largest permuted value and at least .02 above the permuted mean
    out['levels_above_chance'] = [L for L in levels if R[L].mean() > ch['_max'][L] and R[L].mean() - ch[L] >= .02] if ch else None
    return out


def pairdiff(R, a, b, ch=None):
    d = (R[a] - (ch[a] if ch else 0)) - (R[b] - (ch[b] if ch else 0))
    return dict(mean=round(d.mean(), 4), min=round(d.min(), 4), max=round(d.max(), 4), share_positive=round((d > 0).mean(), 3))


# ---------- association of the last vowel with the class; confounds ----------
def fisher_ab(T, coding):
    lv = T.analysisSingularTheme.map(last_vowel); e = T['type_' + coding] == 'External'
    a1, a0 = int((e & (lv == 'a')).sum()), int((~e & (lv == 'a')).sum())
    u1, u0 = int((e & (lv == 'u')).sum()), int((~e & (lv == 'u')).sum())
    tested = (a1 + a0) >= 10 and (u1 + u0) >= 10
    if not tested:
        return dict(a=f'{a1}/{a1+a0}', u=f'{u1}/{u1+u0}', tested=False)
    OR, p = fisher_exact([[a1, a0], [u1, u0]], alternative='greater')
    return dict(a=f'{a1}/{a1+a0}', u=f'{u1}/{u1+u0}', OR=round(float(OR), 2), p=float(p), tested=True, holds=bool(p < .05 and OR > 1))


def mh(tables, one_sided=True):
    """Mantel-Haenszel common OR and CMH test (continuity-corrected), tables [[a,b],[c,d]]."""
    num = den = A = E = Var = 0.0
    for (a, b), (c, d) in tables:
        n = a + b + c + d
        if n < 2:
            continue
        num += a * d / n; den += b * c / n
        A += a; E += (a + b) * (a + c) / n
        Var += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    orr = num / den if den else float('inf')
    z = (A - E - (0.5 if A > E else -0.5)) / math.sqrt(Var) if Var else 0.0
    from scipy.stats import norm
    p = float(1 - norm.cdf(z)) if one_sided else float(2 * (1 - norm.cdf(abs(z))))
    return dict(OR_MH=round(orr, 2), z=round(z, 3), p=p)


def strat_tables(event, group, strata):
    T = []
    for s in sorted(set(strata)):
        m = strata == s
        a = int((event & group & m).sum()); b = int((~event & group & m).sum())
        c = int((event & ~group & m).sum()); d = int((~event & ~group & m).sum())
        T.append([[a, b], [c, d]])
    return T


def logit_lr(S, coding):
    import statsmodels.formula.api as smf
    D = pd.DataFrame(dict(y=(S['type_' + coding] == 'External').astype(int).values,
                          lv=S.analysisSingularTheme.map(last_vowel).values, g=S.gender.values,
                          hum=S.lexiconHumanYN.values, ani=S.lexiconAnimateYN.values,
                          der=S.wordDerivedCategory.fillna('Underived').map(lambda c: c if c in ('Underived', 'Agentives', 'Action Nouns', 'Instrumental Nouns') else 'Other derived').values))
    m0 = smf.logit('y ~ C(lv) + C(g)', D).fit(disp=0)
    out = {}
    for name, add in [('human', 'C(hum)'), ('animate', 'C(ani)'), ('derived', 'C(der)'), ('all three', 'C(hum)+C(ani)+C(der)')]:
        try:
            m1 = smf.logit(f'y ~ C(lv) + C(g) + {add}', D).fit(disp=0, maxiter=200)
            lr = 2 * (m1.llf - m0.llf); df = m1.df_model - m0.df_model
            out[name] = dict(LR=round(lr, 2), df=int(df), p=float(chi2.sf(lr, df)))
        except Exception as e:
            out[name] = dict(error=str(e)[:120])
    return out


def a3(S, A, Z):
    res = {}
    for coding in ('main', 'robust'):
        r = {}
        for name, T, has_loan in (('database', S, True), ('adnor_new', A, False), ('stroomer_new', Z, True)):
            g = T.gender.map(lambda x: 'M' if x in ('M', 'Masculine') else 'F') if 'gender' in T else None
            rr = {'all': fisher_ab(T, coding)}
            for gv in ('M', 'F'):
                rr['gender ' + gv] = fisher_ab(T[g == gv], coding)
            lv = T.analysisSingularTheme.map(last_vowel); e = T['type_' + coding] == 'External'
            sub = lv.isin(['a', 'u'])
            rr['MH over gender'] = mh(strat_tables(e[sub], (lv == 'a')[sub], g[sub].values))
            if has_loan:
                for bv, nm in ((False, 'native'), (True, 'borrowed')):
                    rr[nm] = fisher_ab(T[T.borrowed == bv], coding)
            else:
                rr['native/borrowed'] = 'no loan field'
            r[name] = rr
        lv = S.analysisSingularTheme.map(last_vowel); e = S['type_' + coding] == 'External'
        grp = S.wordDerivedCategory.isin(['Agentives', 'Action Nouns'])
        tabs = strat_tables(e, grp, lv.values)
        r['H_agentive_action (database, one-sided CMH over last-vowel strata)'] = dict(
            strata={s: t for s, t in zip(sorted(set(lv)), tabs)}, **mh(tabs), confirmed=None)
        h = r['H_agentive_action (database, one-sided CMH over last-vowel strata)']; h['confirmed'] = bool(h['p'] < .05 and h['OR_MH'] > 1)
        r['logit LR (database)'] = logit_lr(S, coding)
        res[coding] = r
    return res


# ---------- train on the database, test on new nouns ----------
def oos(S, Z, coding, task, levels, B=2000, seed=20261204):
    ytr = target(S, coding, task).values; yte = target(Z, coding, task).values
    P = {L: np.array(TemplateMatch().fit(keys(S, L).values, ytr).predict(keys(Z, L).values)[0], dtype=object) for L in levels}
    f = {L: round(macro(yte, P[L]), 4) for L in levels}
    prng = np.random.default_rng(seed + 1)
    perms = [prng.permutation(yte) for _ in range(200)]
    ch = {L: float(np.mean([macro(yp, P[L]) for yp in perms])) for L in levels}   # chance: test labels permuted
    rng = np.random.default_rng(seed); n = len(yte); idx = rng.integers(0, n, (B, n))
    diffs = {}
    for e in EDGE:
        for ref in ('vocalised', 'last_vowel'):
            shift = ch[e] - ch[ref]
            d = np.array([macro(yte[i], P[e][i]) - macro(yte[i], P[ref][i]) for i in idx]) - shift
            diffs[f'{e} - {ref}'] = dict(corrected_diff=round(f[e] - f[ref] - shift, 4),
                                         ci95=[round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)])
    return dict(macro_f1=f, chance={L: round(v, 4) for L, v in ch.items()},
                corrected={L: round(f[L] - ch[L], 4) for L in levels}, differences=diffs)


