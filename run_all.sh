#!/bin/sh
# Rebuilds the data and every result file. See README.md for the inputs that must be placed in external/ first.
# Stroomer's list and dictionary are needed for the steps marked [S]; without them, those steps fail and the others run.
set -e
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
python3 prepare/clean_database.py
python3 prepare/annotate_adnor.py
python3 prepare/prepare_stroomer.py          # [S]
python3 prepare/stroomer_regions.py          # [S] (pdftotext; about 15 minutes)
cd analysis
python3 test5_mixed.py
python3 test1_adnor.py
python3 test2_stroomer.py                    # [S]
python3 levels_confounds.py --selftest       # [S]
python3 levels_confounds.py                  # [S] (about 30 minutes)
python3 test4_agentive.py --selftest
python3 test4_agentive.py                    # [S]
python3 dec_labels.py                        # [S]
python3 dec_controls.py                      # [S]
python3 dec_h1_h2.py                         # [S] (about 15 minutes)
python3 dec_describe.py                      # [S]
python3 dec_levels.py                        # [S]
python3 dec_feature_model.py                 # [S]
python3 dec_variation.py                     # [S]
python3 dec_checks_after.py                  # [S]
python3 further_measures.py                  # [S]
python3 reread_chance.py
python3 independent_check.py
python3 check_nirheche.py                    # needs external/nirheche/modeling
python3 figures.py                           # [S]
