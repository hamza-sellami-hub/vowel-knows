"""File locations. Everything is relative to the repository root.

external/predicting-tashlhiyt-plural   clone of github.com/aldo-git-bit/predicting-tashlhiyt-plural
                                       (Alderete et al. 2025), commit dcf8d545
external/stroomer/                     the noun list from Stroomer (2025) and the dictionary PDF
                                       (not distributed; see README)
external/nirheche/                     the modelling files of Nirheche (2026), OSF osf.io/tvgzy
work/                                  intermediate files written by prepare/
results/                               result files written by analysis/
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
EXTERNAL = ROOT / 'external'
WORK = ROOT / 'work'
RESULTS = ROOT / 'results'

DATABASE_REPO = EXTERNAL / 'predicting-tashlhiyt-plural'
DATABASE_RAW = DATABASE_REPO / 'data' / 'tash_nouns.csv'
DATABASE_CLEAN = WORK / 'database_clean.csv'
ADNOR_ANNOTATED = DATA / 'adnor' / 'adnor_annotated.csv'
STROOMER_DIR = EXTERNAL / 'stroomer'
STROOMER_SAMPLE = WORK / 'stroomer_sample.csv'
STROOMER_REGIONS = WORK / 'varieties.csv'
NIRHECHE_DIR = EXTERNAL / 'nirheche' / 'modeling'

for _d in (WORK, RESULTS):
    _d.mkdir(exist_ok=True)
