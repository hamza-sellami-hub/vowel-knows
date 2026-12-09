# Specifications of the tests

This file records what was fixed before each test was run, and when. All dates are in 2026. The tests were each run
once. The scripts in `analysis/` are the scripts that ran, with comments and file paths edited and the run-once
guards removed; rerun on the same inputs, they reproduce the result files (see `README.md`). Changes made after a
specification are listed in `deviations.md`.

## Inputs

| Input | Fixed | SHA-256 |
|---|---|---|
| Cleaned database (`work/database_clean.csv`, built by `prepare/clean_database.py`) | 1 December | `4a877a541db64c36c4fef8aded179ed08a22f902640eda87921db3162ee2dfaf` |
| Held-back set, 315 nouns (`data/heldback_ids.txt`) | 1 December | `801a862a50135bfe1d53ad96079671f23fe987e613b152236def73bf136bf1cc` |
| Types of the Mixed plurals for Test 5 (`data/mixed_types.csv`; columns renamed since) | 2 December, before any prediction for Test 5 was computed | `78bf38915cbd51f2d39ab0c386aa64f37b98d083f3085eb812f525a6d411d1d9` (as frozen) |
| Nouns of Adnor's dictionary (`data/adnor/adnor_annotated.csv`) | 3 December, 01:07; nothing added after | `9ba02a2cf1d1d4b7482f11dd7e1dd230a4100c8f3980f473096c372a92b6f82c` (as frozen; the column `decision_source` has been reworded since) |
| Sample of Stroomer's dictionary (`work/stroomer_sample.csv`) | 3 December, 19:40 | `1cecb6ce503fa3e5adab660dba3965f550ec4c6ace1ed4ec5cc60b7da1cc4254` |

The labels of Adnor's and Stroomer's nouns come from the annotation program (`lib/annotate.py`) applying fixed
rules; they were not checked row by row. On the database's own 1,047 nouns the program agrees with the database on
the class in 95.1% of the nouns and on whether the stem changes in 91.2%. Before Test 2 was run, 40 random entries of
the Stroomer sample (seed 20261203) were checked against the text layer of the dictionary: in 40 of 40, the headword
is followed by "pl." and the listed plural, on the listed page or the next.

Software at the time of the runs: Python 3, scikit-learn 1.9.1, scipy 1.18.1, pandas 3.0.5, numpy 2.5.3.

## Common settings

- Template match: the most frequent class among training nouns with the same key; ties go to the class more frequent
  in the whole training set; a key not seen in training gets the training majority.
- Feature model: logistic regression (C = 1, L2, lbfgs, max_iter 1000, balanced class weights) on the morphological
  and prosodic features of the database repository, with two corrections to the prosodic features, plus edge n-grams
  (1-3) built on the cleaned stems.
- Odds ratios: Woolf 95% interval, 0.5 added to every cell if a cell is 0.

## Test 5 (specified 1 December, 17:19; run 2 December)

Mixed plurals of the type "A+-n" are predicted to be Internal more often than Mixed plurals of the type "-an".
All 1,047 nouns, the database's own labels, three-way task, 10-fold cross-validation stratified by the label
(seed 42), out-of-fold predictions. Two models: template match on the vocalized template, and the feature model.
One-sided Fisher exact test for each model, alpha .05. Supported if both are significant, not supported if neither,
inconclusive otherwise. Script: `analysis/test5_mixed.py`. Result: not supported.

## Test 1 (specified 3 December, before the run; run 3 December, 01:53)

Among the 348 nouns of Adnor's dictionary whose singular is not in the database, stems whose last vowel is *a* have an
External plural more often than stems whose last vowel is *u*. One-sided Fisher exact test; minimum 30 nouns in each
group; Holm's correction at alpha .05 over this test and one further test on the same nouns, both entering the
correction even if one is below its minimum. Outcome-free group sizes known before the run: last vowel *a* 152,
*i* 114, *u* 72, none 10. Script: `analysis/test1_adnor.py`. Result: confirmed.

## Test 2 (specified 3 December, 19:40; run 3 December, 20:16)

The same prediction on the 2,643 new nouns of Stroomer's dictionary (singular neither in the database nor in Adnor's
dictionary). One-sided Fisher exact test; minimum 30 nouns in each group; Holm's correction at alpha .05 over this
test and three further tests on the same nouns. Outcome-free sizes known before the run: last vowel *a* 885, *i* 896,
*u* 644, none 218. No tabulation of class by any property of the singular had been made on this dictionary.
Script: `analysis/test2_stroomer.py`. Result: confirmed.

## Comparison of levels and Test 3 (specified 4 December, before the run; run 4 December, 11:49)

Script: `analysis/levels_confounds.py` (its header gives every setting).

- Codings: main (every *-an* plural Mixed) and robust (an *-an* plural with a consonant-final singular stem and an
  unchanged stem External); the database's own labels in the comparison of levels only. Database counts: main
  External 587, Internal 291, Mixed 169; robust 612, 291, 144.
- Comparison of levels: 100 ten-fold divisions (seeds 1000-1099); Macro-F1 corrected by the level's mean with
  permuted labels (100 permutations); a level is the stable winner if it has the highest corrected score among the
  five levels of Nirheche (2026) in at least 95 of the 100 divisions.
- Test 3: agentive and action nouns have an External plural more often than other nouns with the same last vowel.
  One-sided Cochran-Mantel-Haenszel test over the last-vowel strata, database, main coding, alpha .05.
  Result: confirmed.
- Checks run before (`--selftest`): permuted labels give no stable winner and no level above chance; a level
  identical to the label is the stable winner in 20 of 20 divisions.

## Test 4 (specified 4 December, 12:18; run 4 December, 12:19)

Among the new masculine nouns of Stroomer's dictionary, nouns whose singular begins with *am-* or *an-* have an
External plural more often than other nouns with the same last vowel. One-sided Cochran-Mantel-Haenszel test over
the last-vowel strata (*a*, *i*, *u*, none), main coding, alpha .05; minimum 30 nouns in the group. Check run before
(`--selftest`): on the database, with the group shuffled within strata 500 times, 2.8% of runs confirmed (at most 8%
required). In that version the strata were shuffled in an order that varied between runs, so the share varied
(2.8% to 4.2% in reruns); the script here shuffles them in a fixed order and gives 3.6%. Only the group
sizes had been tabulated on this dictionary before the run. Script: `analysis/test4_agentive.py`. Result: confirmed.

## H1 and H2 (specified 8 December, 15:37; run 8 December, 15:57)

- H1: U(last vowel) is at least .5 × U(vocalized template) for the suffix decision (a).
- H2: U(vocalized template) on the change of the stem among suffixed *i* and *u* stems (b′) is lower than on the
  suffix decision (a).
- Training: the 1,047 database nouns; test: Stroomer's 2,643 new nouns; main coding.
- U = 1 − H(test | key) / H(test | prior), in bits, from template-match counts per key smoothed toward the training
  prior with weight 1. For H2, b′ is trained on the database's suffixed *i* and *u* stems and tested on the suffixed
  *i* and *u* stems among the new nouns.
- 97.5% percentile intervals from 2,000 resamples of the test nouns (seed 20261208). H1 is confirmed if the interval
  of the ratio lies entirely at or above .5, falsified if entirely below, inconclusive otherwise. H2 is confirmed if
  the interval of the difference lies entirely above 0, falsified if entirely at or below 0, inconclusive otherwise.
- Checks required before the run (`analysis/dec_controls.py`): C-shuffle, C-identity, C-pairing, C-subset,
  C-bootstrap. H1 and H2 may run only if they pass.
- Amendment 1 (15:51, before any value of H1 or H2 on the real labels): every U is corrected by subtracting its mean
  over 200 permutations of the training labels (seed 20261209); C-shuffle and C-bootstrap replaced (see
  `deviations.md`).
- Amendment 2 (15:56, before the run): the correction uses 1,000 permutations; C-shuffle passes if, for each
  quantity, the mean of 50 further permutations (seed 20261210) lies within 3 standard errors of the correction.
  Hypotheses, thresholds, intervals, resamples and seed unchanged.
- Script: `analysis/dec_h1_h2.py`. Results: H1 confirmed (ratio .720, 97.5% interval [.600, .873]); H2 confirmed
  (difference .153, [.078, .223]).

Every other analysis in the repository is exploratory.
