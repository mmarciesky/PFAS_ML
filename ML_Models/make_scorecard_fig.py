"""Scorecard figure for the DFT ML models: scale-relative accuracy (MAE/IQR)
with the STRONG / USABLE / WEAK thresholds drawn on."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

plt.rcParams.update({
    'font.size': 17, 'axes.labelsize': 19, 'axes.titlesize': 19,
    'xtick.labelsize': 17, 'ytick.labelsize': 18, 'legend.fontsize': 16,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 200,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})

TEAL, RUST, GREY = '#1f6f8b', '#b4561f', '#8c8c8c'

d = pd.read_csv('model_analysis_summary_scaled.csv')
d = d[~d.model.str.contains('archived', case=False, na=False)]

# prefer the deployed scale-relative number, then five-seed, then the plain one
def best_ratio(r):
    for c in ('deployed_MAE_over_IQR', 'five_seed_MAE_over_IQR', 'MAE_over_IQR'):
        v = r.get(c)
        if pd.notna(v):
            return float(v), c
    return np.nan, None


LABEL = {
    'BDE (deployed, Oct 2026)': 'Per-bond BDE',
    'homo_lumo_gap': 'HOMO–LUMO gap',
    'logKaw': 'log$K_{aw}$',
    'oxidation_potential': 'Oxidation potential',
    'logKow': 'log$K_{ow}$',
    'dipole_moment': 'Dipole moment',
    'reduction_potential': 'Reduction potential',
}

rows = []
for _, r in d.iterrows():
    ratio, src = best_ratio(r)
    if np.isnan(ratio):
        continue
    rows.append({'name': LABEL.get(r.model, r.model), 'ratio': ratio, 'src': src})
t = pd.DataFrame(rows).sort_values('ratio')

colors = [TEAL if v <= 0.15 else (GREY if v <= 0.33 else RUST) for v in t.ratio]

fig, ax = plt.subplots(figsize=(7.4, 6.2))
y = np.arange(len(t))
ax.barh(y, t.ratio, color=colors, height=0.62, zorder=3)
ax.set_yticks(y); ax.set_yticklabels(t.name)
ax.invert_yaxis()

ax.axvline(0.15, color=TEAL, lw=1.8, ls='--', zorder=2)
ax.axvline(0.33, color=RUST, lw=1.8, ls='--', zorder=2)
ax.set_xlim(0, 0.46)
ax.set_xlabel('MAE ÷ the property’s IQR')
ax.text(0.15, -0.95, ' strong', color=TEAL, fontsize=16, va='bottom', ha='left')
ax.text(0.33, -0.95, ' weak', color=RUST, fontsize=16, va='bottom', ha='left')

for yi, v in zip(y, t.ratio):
    ax.text(v + 0.008, yi, '%.3f' % v, va='center', ha='left', fontsize=16,
            color='#333333', zorder=4)

ax.grid(axis='x', color='#e6e6e6', zorder=0)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('fig_dft_scorecard.png')
plt.close(fig)

print(t.to_string(index=False))
print('saved fig_dft_scorecard.png')
