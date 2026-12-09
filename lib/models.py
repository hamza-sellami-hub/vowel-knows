"""Analogical models.

All models take, for each noun, a representation key (from levels.py) and predict a label.
Training data never includes the test noun (callers pass fold indices).
"""
import math
from collections import Counter


def _argmax(counts, tie_break=None, order=None):
    """Most frequent label. Ties: higher count in `tie_break` (a Counter over the whole training
    set), else first label met (`order`, insertion order), which is what Nirheche's code does."""
    best = max(counts.values())
    tied = [lab for lab, c in counts.items() if c == best]
    if len(tied) == 1:
        return tied[0]
    if tie_break is not None:
        tb = max(tie_break.get(l, 0) for l in tied)
        tied = [l for l in tied if tie_break.get(l, 0) == tb]
    return tied[0]


class TemplateMatch:
    """Most frequent label among training nouns sharing the key; fallback when none share it.

    fallback: 'global' = training majority; 'group' = majority within the noun's group
    (gender for Tashlhiyt, category for Darija), global if the group is unseen.
    tie: 'global' = ties go to the label more frequent in the whole training set (design);
         'first'  = first label met, insertion order (to reproduce Nirheche's scripts exactly).
    """
    def __init__(self, fallback='global', tie='global'):
        self.fallback, self.tie = fallback, tie

    def fit(self, keys, labels, groups=None):
        self.by_key, self.by_group, self.glob = {}, {}, Counter()
        groups = groups if groups is not None else [None] * len(keys)
        for k, y, g in zip(keys, labels, groups):
            self.by_key.setdefault((g, k), Counter())[y] += 1
            self.by_group.setdefault(g, Counter())[y] += 1
            self.glob[y] += 1
        return self

    def predict_one(self, key, group=None):
        tb = self.glob if self.tie == 'global' else None
        c = self.by_key.get((group, key))
        if c:
            return _argmax(c, tb), False
        if self.fallback == 'group' and self.by_group.get(group):
            return _argmax(self.by_group[group], tb), True
        return _argmax(self.glob, tb), True

    def predict(self, keys, groups=None):
        groups = groups if groups is not None else [None] * len(keys)
        out = [self.predict_one(k, g) for k, g in zip(keys, groups)]
        return [p for p, _ in out], [f for _, f in out]


def lower_confidence_limit(hits, scope, z=1.15):
    """Albright (2002) / Albright & Hayes (2003) adjusted reliability: 75% lower confidence limit
    (z = 1.15) on the smoothed proportion (hits + 0.5) / (scope + 1)."""
    p = (hits + 0.5) / (scope + 1)
    return p - z * math.sqrt(p * (1 - p) / scope) if scope > 0 else 0.0


class Adaptive:
    """Back-off over levels (finest first): each level's gang proposes its majority label with an
    adjusted reliability; the most reliable proposal wins (ties -> finer level). Records the level."""
    def __init__(self, level_names, tie='global'):
        self.level_names, self.tie = level_names, tie

    def fit(self, keys_by_level, labels):
        self.tms = {lv: TemplateMatch(tie=self.tie).fit(keys_by_level[lv], labels) for lv in self.level_names}
        self.glob = Counter(labels)
        return self

    def predict_one(self, key_by_level):
        best = None
        for lv in self.level_names:                       # finest first
            c = self.tms[lv].by_key.get((None, key_by_level[lv]))
            if not c:
                continue
            lab = _argmax(c, self.glob if self.tie == 'global' else None)
            rel = lower_confidence_limit(c[lab], sum(c.values()))
            if best is None or rel > best[2]:
                best = (lab, lv, rel)
        if best is None:
            return _argmax(self.glob), 'fallback', None
        return best

    def predict(self, keys_by_level):
        n = len(next(iter(keys_by_level.values())))
        return [self.predict_one({lv: keys_by_level[lv][i] for lv in self.level_names}) for i in range(n)]


def edit_distance(a, b, cost, ins=1.0):
    prev = [j * ins for j in range(len(b) + 1)]
    for i, x in enumerate(a):
        cur = [(i + 1) * ins]
        for j, y in enumerate(b):
            cur.append(min(prev[j + 1] + ins, cur[j] + ins, prev[j] + (0.0 if x == y else cost(x, y))))
        prev = cur
    return prev[-1]


class GCM:
    """GCM restricted to training nouns sharing the key (Nosofsky 1986; Dawdy-Hesterberg &
    Pierrehumbert 2014; Nirheche 2026). Gang score = sum of exp(-(d/s)^p) over its members.
    cost(x, y) gives the substitution cost of two segments (attention weights live there)."""
    def __init__(self, cost, s=0.3, p=1, fallback='global', tie='global'):
        self.cost, self.s, self.p, self.fallback, self.tie = cost, s, p, fallback, tie

    def fit(self, keys, segs, labels, groups=None):
        groups = groups if groups is not None else [None] * len(keys)
        self.lex = {}
        for k, sg, y, g in zip(keys, segs, labels, groups):
            self.lex.setdefault((g, k), []).append((sg, y))
        self.tm = TemplateMatch(self.fallback, self.tie).fit(keys, labels, groups)
        return self

    def predict_one(self, key, seg, group=None):
        nb = self.lex.get((group, key))
        if not nb:
            return self.tm.predict_one(key, group)
        scores = {}
        for sg, y in nb:
            d = edit_distance(seg, sg, self.cost)
            scores[y] = scores.get(y, 0.0) + math.exp(-((d / self.s) ** self.p))
        return max(scores, key=scores.get), False
