"""Edge n-grams of the singular stem (first and last 1-3 segments), as binary features."""
import re, pandas as pd
TOK = re.compile(r'.ʷ?')
def tokens(s): return TOK.findall(s)
def edge_ngrams(s):
    t = tokens(s); out = set()
    for n in (1, 2, 3):
        if len(t) >= n:
            out.add('^' + ''.join(t[:n])); out.add(''.join(t[-n:]) + '$')
    return out
def build(themes):
    rows = {rid: edge_ngrams(th) for rid, th in themes.items()}
    feats = sorted(set().union(*rows.values()))
    M = pd.DataFrame(0, index=themes.index, columns=feats, dtype='int8')
    for rid, fs in rows.items(): M.loc[rid, list(fs)] = 1
    return M
