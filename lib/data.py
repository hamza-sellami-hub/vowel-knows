"""The cleaned database, folds, and the features of the feature model (Alderete & Sellami 2026)."""
import hashlib
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from paths import DATABASE_CLEAN, DATABASE_REPO

DATA = DATABASE_CLEAN
DATA_SHA256 = '4a877a541db64c36c4fef8aded179ed08a22f902640eda87921db3162ee2dfaf'
REPO = str(DATABASE_REPO) + '/'


def load_nouns():
    """The 1,047 nouns in scope, indexed and sorted by recordID; refuses a file that differs from the one analyzed."""
    h = hashlib.sha256(open(DATA, 'rb').read()).hexdigest()
    if h != DATA_SHA256:
        raise SystemExit(f'data file changed: {h}')
    P = pd.read_csv(DATA)
    S = P[P.in_scope_A == True].set_index('recordID').sort_index()
    if len(S) != 1047:
        raise SystemExit('expected 1,047 in-scope nouns')
    return S


def folds(y, k=10, seed=42):
    """10 folds stratified by the outcome label, seed 42. y: Series in a fixed order."""
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def lrmp_features(S, drop=()):
    """Inputs of the feature model for the nouns in S: the morphological (m_) and prosodic (p_) features of
    the database repository, with two corrections to the prosodic features, plus edge n-grams (1-3)
    built on the cleaned stems."""
    from ngrams import build
    X = pd.read_csv(REPO + 'features/X_macro_has_suffix.csv', index_col=0).loc[S.index]
    m = X[[c for c in X if c.startswith('m_')]]
    p = X[[c for c in X if c.startswith('p_')]].rename(columns={
        'p_lh_final_weight': 'p_LH_ends_L', 'p_lh_initial_weight': 'p_LH_initial_weight',
        'p_lh_less_2_syllables': 'p_LH_less_2_syllables', 'p_lh_all_heavy': 'p_LH_all_heavy',
        'p_foot_unparsed_final': 'p_foot_residue_right'}).drop(columns=['p_lh_all_light'], errors='ignore')
    p['p_LH_ends_L'] = 1 - p['p_LH_ends_L']
    p['p_foot_residue_right'] = S['p_stem_sing_foot'].str.endswith('l').fillna(False).astype(int)
    p = pd.concat([p, S[['p_LH_count_heavies', 'p_LH_count_moras', 'p_foot_count_feet', 'p_foot_residue']]], axis=1)
    ng = build(S['analysisSingularTheme'])
    X = pd.concat([m, p, ng], axis=1).astype(float)
    return X[[c for c in X if not any(c.startswith(d) for d in drop)]]
