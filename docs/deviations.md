# Deviations from the specifications

Each entry gives the date (2026), what changed, why, and whether any result bearing on the change had been seen.

## 2 December: the two types of Mixed plural (Test 5)

The specification excluded the 12 Mixed nouns with both Ablaut and Final A as ambiguous. On review, the author typed
them as *-an* (the *a* of the plural is adjacent to the suffix; the vowel change of the stem is separate) and retyped
6 further nouns. Test 5 uses these types (68 *-an*, 32 *A+-n*); the specified exclusion is reported beside it as a
sensitivity analysis (56 and 32), not as the test. No prediction for Test 5 had been computed when the list was
fixed (`data/mixed_types.csv`).

## 3 December: annotation of Adnor's dictionary

The specification had the author check the flagged rows against the dictionary and annotate the class and the stem
change row by row. The sheet (846 rows) was too large for that, so the author fixed rules instead (Arabic loans: the
plural decides; compounds out; a feminine *-tt* read from the plural; adjective-type *i-* plurals out; initial vowels
by the criterion of constancy, El Hamdi 2018, and the database's rule for *i-*; first variant only; and others listed
in `prepare/annotate_adnor.py` and `lib/annotate.py`) and decided 9 rows individually. The labels are those of the
program applying these rules; they were not checked row by row. No analysis of levels or classes had been run on
the dictionary.

## 3 December: an error in the scope rule for Adnor's dictionary

The rule "the plural drops the singular *i-* (adjective type)" also excluded 4 nouns whose plural has the
alternating prefix *a-* (*id/adan*, *iggig/aggagn*, *ils/alsiwn*, *iskr/askarn*); the rule was meant to exclude only
plurals without a prefix (*ibasl/basln*). The error was found after the sample had been frozen, and the sample was not
changed; Test 1 was run on it as frozen. The rule for Stroomer's dictionary (`prepare/prepare_stroomer.py`) has the
error corrected.

## 3 December, 19:40: Test 2 started by mistake

The script of Test 2 started before the check of forms against the dictionary had been recorded, because the
condition it looked for was matched by the text that recorded the settings. It was stopped after about two minutes;
it had produced no result and printed nothing. The condition was made exact, and the test was run at 20:16 after the
check had passed. Tests, sample and rules were unchanged.

## 4 December: chance correction of Macro-F1, before the comparison of levels was run

The checks of the comparison of levels showed that, with permuted labels, raw Macro-F1 of template match rises with
the number of distinct keys (database, permuted labels: vocalized template .286 against last vowel .239 for the three
classes; .477 against .361 for External against the rest). The stability rule was therefore changed, before any
result of the comparison was seen, to compare levels on Macro-F1 minus the level's own mean with permuted labels
(100 permutations), and the uncertainty coefficient was reported beside it.

## 4 December, 12:13: earlier comparisons reread with the correction (exploratory)

The comparison of levels on the exploration set, made earlier with raw Macro-F1, was recomputed with the correction
(`analysis/reread_chance.py`; Supplement S1 of the paper). With the correction, the vocalized template is .007 ahead
of the last vowel for External against the rest, not .095.

## 5 December: further measures (exploratory)

Accuracy, kappa and further breakdowns of the same data were computed after the tests had been run
(`analysis/further_measures.py`). They are not tests.

## 8 December: checks of H1 and H2

Two of the checks required before H1 and H2 failed as first written (`results/decisions/controls.json`), before any
value of H1 or H2 on the real labels had been computed.

1. C-shuffle required |mean U| < .02 and max U < .05 with the training labels permuted. The criterion was two-sided:
   out of sample, a level with many keys gets a negative U under permuted training labels (vocalized template, mean
   −.077), which is a bias toward confirming H1 and H2, not a fault of the code.
2. C-bootstrap permuted the test labels, which does not measure that bias.

Amendment 1 (15:51) corrected every U by its mean under 200 permutations of the training labels and replaced the two
checks (`docs/specifications.md`). Its C-shuffle, with a tolerance of ±.01 for the mean of 50 further permutations,
failed for U(vocalized template, a): −.0127 (`results/decisions/controls_amended.json`, written by the version of
`dec_h1_h2.py` that implemented amendment 1). The tolerance was below the Monte Carlo error of 50 permutations.
Amendment 2 (15:56) raised the permutations to 1,000 and judged C-shuffle within 3 standard errors. The amended checks
passed (z = −1.63, −2.17, 0.16; `results/decisions/controls_amended2.json`), and H1 and H2 were run. Hypotheses,
thresholds, intervals, resamples and seed were not changed.

## 8 December, 16:35: an exploratory observation withdrawn

An observation that *u* stems beginning with a vowel are never Internal in Stroomer's new nouns (0 of 34) was an
effect of the annotation rule for the dictionaries, under which an initial *a* counts as part of the stem only if the
plural keeps it. In the database, whose rule follows the construct state, 7 of 19 such nouns are Internal. The
observation is not used. Stems whose only vowel is such an initial vowel are 40 of Stroomer's 2,643 new nouns.

## 8 December, after H1 and H2: two robustness checks (exploratory)

`analysis/dec_checks_after.py`: the null for b′ with the labels shuffled only among the suffixed *i* and *u* stems of
the training set (corrected U(b′) .091, difference .166, against .103 and .153 as run), and H1 and H2 under the
alternative coding (ratio .72, difference .129). A first attempt at the second check permuted the main labels under
the alternative coding, which does not match its null, and was discarded.
