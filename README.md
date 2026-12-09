# The vowel knows: data and code

Data, code and results for

> Sellami, Hamza. 2026. The vowel knows: Predicting sound and broken plurals in Tashlhiyt Berber. Manuscript.

The paper asks how far the singular of a Tashlhiyt noun predicts its plural class (External, Internal or Mixed),
treating the class as two decisions: whether the plural takes a suffix, and whether a suffixed plural changes its
stem. Its tests and hypotheses were specified before they were run (`docs/specifications.md`); changes made after a
specification are recorded in `docs/deviations.md`.

## Contents

```
lib/        shared code: file locations, levels of representation, template match, codings, annotation program
prepare/    building the noun lists from their sources
analysis/   one script per test or analysis; each writes its result to results/
data/       inputs distributed with the repository
results/    the result files reported in the paper
docs/       specifications of the tests and record of deviations
external/   sources that are not distributed (see below); create it yourself
work/       intermediate files written by prepare/
```

## Sources

| Source | Where it goes | Distributed here? |
|---|---|---|
| Database of Alderete et al. (2025), [github.com/aldo-git-bit/predicting-tashlhiyt-plural](https://github.com/aldo-git-bit/predicting-tashlhiyt-plural), commit `dcf8d545` | `external/predicting-tashlhiyt-plural/` | No: clone it. `prepare/clean_database.py` rebuilds the cleaned file used in the paper and checks its SHA-256; every change is listed with its reason in `data/database_changes.csv`. |
| Adnor (2004), *An electronic Tashlhit-English dictionary (prototype)* | `data/adnor/` | Yes: the transcribed noun entries and their annotation (`data/adnor/README.md`). |
| Stroomer (2025), *Dictionnaire berbère tachelḥiyt–français* (Brill), and the author's list of its nouns with their plurals | `external/stroomer/stroomer.pdf`, `external/stroomer/stroomer_raw.xlsx` | No: the list reproduces the dictionary, whose publisher holds the rights. The code that builds the sample from it is included, with the SHA-256 of the sample analyzed. Results on these nouns are given as counts and statistics only. |
| Nirheche (2026), modelling files, [osf.io/tvgzy](https://osf.io/tvgzy) | `external/nirheche/modeling/` | No: download them. Used only to check the implementation of the models. |

## Running

Python 3.13 with the packages in `requirements.txt`; `pdftotext` (poppler) for `prepare/stroomer_regions.py`.

```
pip install -r requirements.txt
git clone https://github.com/aldo-git-bit/predicting-tashlhiyt-plural external/predicting-tashlhiyt-plural
(cd external/predicting-tashlhiyt-plural && git checkout dcf8d545)
./run_all.sh
```

`run_all.sh` lists the steps in order. Steps marked `[S]` need Stroomer's list; the others run from the files
distributed here and the database repository. Every script can also be run on its own from its folder.

## Where each result comes from

Section numbers refer to the paper; S1–S4 to its supplementary materials.

| Paper | Script | Result file |
|---|---|---|
| §3.1 the cleaned database | `prepare/clean_database.py` | `work/database_clean.csv`, `data/database_changes.csv` |
| §3.2 annotation of the two dictionaries; agreement with the database (95.1%, 91.2%) | `prepare/annotate_adnor.py`, `prepare/prepare_stroomer.py`, `lib/annotate.py` (run as a script for the agreement) | `data/adnor/adnor_annotated.csv` |
| §2.3, §5.1, §5.5, §5.6, §6.1 counts by last vowel, derivation and template | `analysis/dec_describe.py` | `results/decisions/d1_counts.csv`, `d5_island.csv` |
| §5.2 Tests 1 and 2 (program labels) | `analysis/test1_adnor.py`, `analysis/test2_stroomer.py` | `results/test1_adnor.json`, `test2_stroomer.json` |
| §5.2 Tests 1 and 2 under the main coding; §5.3 gender and origin; §5.5 Test 3 and the logistic regression | `analysis/levels_confounds.py` | `results/levels_confounds.json` (key `A3`) |
| §5.2 suffix by last vowel; Figure 1 | `analysis/further_measures.py` (`R3`), `analysis/figures.py` | `results/further_measures_posthoc.json`, `results/figures/fig_suffix_by_vowel.png` |
| §5.3 regions | `prepare/stroomer_regions.py`, `analysis/dec_variation.py` | `results/decisions/d4_variation.csv` |
| §5.4, §7 levels on the database (stability, kappa, U); S1 | `analysis/levels_confounds.py`, `analysis/further_measures.py` (`R1`, `R8`) | `results/levels_confounds.json` (keys `A1_A2_A4`, `A5`), `results/levels_splits_*.csv` |
| §5.4, §7 levels on new nouns | `analysis/levels_confounds.py` (`A2_oos_stroomer`), `analysis/further_measures.py` (`R2`) | as above |
| §5.4, §6.2 H1 and H2; S3 checks | `analysis/dec_controls.py`, `analysis/dec_h1_h2.py` | `results/decisions/controls*.json`, `h1_h2.json` |
| §5.5 Test 4 and its strata | `analysis/test4_agentive.py`, `analysis/further_measures.py` (`R6`) | `results/test4_agentive.json`, `further_measures_posthoc.json` |
| §6.1 levels for each decision; Figure 2 | `analysis/dec_levels.py`, `analysis/figures.py` | `results/decisions/d2_levels.csv`, `results/figures/fig_levels_two_decisions.png` |
| §7 Test 5; S2 | `analysis/test5_mixed.py` | `results/test5_mixed.json` |
| S1 raw and corrected scores on the exploration set | `analysis/reread_chance.py` | `results/reread_chance_posthoc.json` |
| S3 robustness checks after H1 and H2 | `analysis/dec_checks_after.py` | `results/decisions/h2_within_null_posthoc.json`, `h1_h2_robust_coding_posthoc.json` |
| S4 feature model | `analysis/dec_feature_model.py` | `results/decisions/d3_benchmark.csv` |
| §4.3 second implementation of template match | `analysis/independent_check.py` | `results/independent_check.json` |
| §4.3 reproduction of Nirheche (2026) | `analysis/check_nirheche.py` | `results/nirheche_check.csv` |

Names in the code: `vocalised` is the vocalized template, `abstract_cv` the abstract CV template, `edge2`–`edge4`
the right edges of two to four segments; `main` and `robust` are the main and alternative codings of the paper
(§2.2) and `old` the database's own labels; `a`, `b`, `b_prime` and `rev` are the decisions (`lib/decisions.py`).
The column `in_scope_A` of the cleaned database marks the 1,047 nouns of the study, and `split_A` the exploration
set (732) and the held-back set (315).

## Reproducibility

Each test was run once, on the date given in `docs/specifications.md`. The scripts here are the scripts that ran,
with their comments and file paths edited, the steps that guarded against a second run removed, and the further
tests on the two dictionaries that lie outside the paper taken out (their p-values, which enter Holm's correction
for Tests 1 and 2, are given as constants). Rerun on the same inputs, they reproduce the result files: the cleaned
database and the two samples have the SHA-256 recorded in the scripts, and the results of every test and analysis
are identical, with two exceptions of no consequence. The feature model (`dec_feature_model.py`) can differ between
runs in the third decimal of single repetitions (the solver is not bit-reproducible); its means, as reported, do not
change. The check of Test 4 (`test4_agentive.py --selftest`) now shuffles the strata in a fixed order
(`docs/specifications.md`). Figures are redrawn from the result files.

## Licence

Code: MIT (`LICENSE`). Data and results: CC BY 4.0, with the exceptions stated in `LICENSE-DATA`.

## Citation

Please cite the paper above and, for the sources, Alderete et al. (2025), Adnor (2004) and Stroomer (2025).
