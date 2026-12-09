"""The two figures of the paper.
Figure 1 (fig_suffix_by_vowel.png): share of nouns whose plural has a suffix (External or Mixed), by the last vowel of
the singular stem, in the database and in the new nouns of Adnor's and Stroomer's dictionaries (main coding); error
bars are Wilson 95% intervals.
Figure 2 (fig_levels_two_decisions.png): corrected Macro-F1 of template match by level on the database (100 ten-fold
divisions, from results/decisions/d2_levels.csv), (a) for the suffix decision over all 1,047 nouns and (b) for the
change of the stem among the 346 suffixed i and u stems. Dark bars: levels that keep vowel quality; light bars:
levels that keep only the shape of the stem.
Output: results/figures/.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from paths import RESULTS
from dec_labels import load_all

OUT = RESULTS / 'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'custom', 'mathtext.it': 'Liberation Serif:italic', 'mathtext.rm': 'Liberation Serif',
                     'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'normal',
                     'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False,
                     'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def figure1():
    S, A, Z = load_all()
    lex = [('Database (1,047)', S), ("Adnor, new nouns (348)", A), ("Stroomer, new nouns (2,643)", Z)]
    vowels = ['a', 'i', 'u', 'none']; cols = ['#3b6fb6', '#e08a2c', '#8c8c8c']; w = 0.26
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    handles = []
    for j, ((name, T), c) in enumerate(zip(lex, cols)):
        ks = [int(((T.lv == v) & (T.a == 'suffix')).sum()) for v in vowels]; ns = [int((T.lv == v).sum()) for v in vowels]
        p = np.array(ks) / np.array(ns); lo, hi = zip(*[wilson(k, n) for k, n in zip(ks, ns)])
        x = np.arange(4) + (j - 1) * w
        handles.append(ax.bar(x, p, w * 0.92, color=c, label=name, zorder=2))
        ax.errorbar(x, p, yerr=[p - np.array(lo), np.array(hi) - p], fmt='none', ecolor='#333333', elinewidth=0.7, capsize=1.5, zorder=3)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(['a', 'i', 'u', 'no vowel'])
    for t in ax.get_xticklabels()[:3]: t.set_style('italic')
    ax.set_xlabel('Last vowel of the singular stem'); ax.set_ylabel('Share with a suffixed plural')
    ax.set_ylim(0, 1.0); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(['0', '.25', '.50', '.75', '1'])
    ax.set_title(r'Stems in $\it{u}$ take a suffix far less often, in all three lexicons', loc='left')
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.32)
    fig.savefig(OUT / 'fig_suffix_by_vowel.png'); plt.close(fig)


def figure2():
    d2 = pd.read_csv(RESULTS / 'decisions' / 'd2_levels.csv')
    levels = [('consonant_count', 'Consonant count', False), ('abstract_cv', 'Abstract CV template', False), ('vocalised', 'Vocalized template', True),
              ('melody', 'Vowel melody', True), ('last_vowel', 'Last vowel', True), ('edge4', 'Right edge, four segments', True)]
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.7), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, task in ((axs[0], 'a'), (axs[1], 'b_prime_iu')):
        v = d2[d2.task == task].set_index('level')['corrected']
        ys = np.arange(len(levels))[::-1]
        for y, (k, lab, vq) in zip(ys, levels):
            ax.barh(y, v[k], 0.62, color='#3b6fb6' if vq else '#b8c7de', zorder=2)
            ax.text(max(v[k], 0) + 0.008, y, f"{v[k]:.3f}".replace('0.', '.').replace('-.', '−.'), va='center', fontsize=7)
        ax.axvline(0, color='#555555', lw=0.6)
        ax.set_xlim(-0.01, 0.45); ax.set_xticks([0, .2, .4]); ax.set_xticklabels(['0', '.2', '.4'])
        ax.set_xlabel('Corrected Macro-F1')
    axs[0].set_title('Suffix', loc='left')
    axs[1].set_title(r'Stem change ($\it{i}$, $\it{u}$ stems)', loc='left')
    axs[0].set_yticks(np.arange(len(levels))[::-1]); axs[0].set_yticklabels([l[1] for l in levels])
    fig.legend(handles=[Patch(color='#3b6fb6', label='level keeps vowel quality'), Patch(color='#b8c7de', label='level keeps shape only')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.02))
    fig.subplots_adjust(bottom=0.27)
    for ax, letter in ((axs[0], 'a'), (axs[1], 'b')):
        ax.text(-0.06, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='right')
    fig.savefig(OUT / 'fig_levels_two_decisions.png'); plt.close(fig)


if __name__ == '__main__':
    figure1(); figure2()
