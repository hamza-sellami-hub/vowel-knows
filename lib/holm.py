"""Holm's step-down correction (Holm 1979) at alpha .05."""


def holm_significant(p, others, alpha=.05):
    """Is the test with p-value p significant under Holm's method, together with the tests whose p-values are in others?"""
    ps = sorted([p] + list(others)); m = len(ps)
    for j, q in enumerate(ps):
        if q >= alpha / (m - j):
            return False
        if q == p:
            return True
    return True
