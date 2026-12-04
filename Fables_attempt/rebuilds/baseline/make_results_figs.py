"""Slide figures: the honest win/loss picture across all endpoints (both tiers),
and the LD50 arm comparison. Uses the SAME test as build_table.py's
beats_control: best_mean + max(sds) < control_mean."""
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
    'xtick.labelsize': 17, 'ytick.labelsize': 16, 'legend.fontsize': 16,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 200,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})
TEAL, RUST, GREY, SAND = '#1f6f8b', '#b4561f', '#9a9a9a', '#c9a227'

NICE = {
    'boiling_point': 'Boiling point', 'melting_point': 'Melting point',
    'vapour_pressure': 'Vapour pressure', 'water_solubility': 'Water solubility',
    'fraction_unbound': 'Fraction unbound', 'hlm_clearance': 'HLM clearance',
    'rlm_clearance': 'RLM clearance', 'ppb_human': 'Plasma binding, human',
    'ppb_rat': 'Plasma binding, rat', 'mdr1_efflux': 'MDR1 efflux',
    'solubility_ph68': 'Solubility pH 6.8', 'acute_oral_ld50': 'Acute oral LD50',
    'thyroid_in_vitro': 'Thyroid in vitro', 'radiative_efficiency': 'Radiative efficiency',
}

b = pd.read_csv('BASELINE_TABLE.csv')


def margin(df):
    """Gap over the control in units of the spread used by beats_control."""
    sd = np.nanmax(np.vstack([df.ours_leak_free_sd.fillna(0).values,
                              df.control_sd.fillna(0).values]), axis=0)
    sd = np.where(sd <= 0, np.nan, sd)
    return (df.control_rmse.values - df.ours_leak_free_rmse.values) / sd


rows = []
for tier in ('all', 'fluorinated'):
    t = b[b.tier == tier].copy()
    t['margin'] = margin(t)
    t['name'] = t.endpoint.map(NICE).fillna(t.endpoint)
    t['tier'] = tier
    rows.append(t)
both = pd.concat(rows)

piv = both.pivot_table(index='name', columns='tier', values='margin')
fam = both[both.tier == 'fluorinated'].set_index('name').best_family
order = piv['fluorinated'].fillna(-99).sort_values().index
piv = piv.loc[order]

fig, ax = plt.subplots(figsize=(8.2, 6.8))
y = np.arange(len(piv))
h = 0.36
ax.barh(y + h / 2, piv['all'], height=h, color=GREY, zorder=3, label='All molecules')
ax.barh(y - h / 2, piv['fluorinated'], height=h, color=TEAL, zorder=3, label='Fluorinated only')
ax.axvline(1.0, color=RUST, lw=2.2, ls='--', zorder=4)
ax.axvline(0, color='#555555', lw=1.1, zorder=4)
ax.set_yticks(y); ax.set_yticklabels(piv.index)
ax.set_xlabel('Gap over control, in spread units')
ax.text(1.0, len(piv) - 0.25, '  real win', color=RUST, fontsize=16, va='top', ha='left')
ax.legend(loc='lower right')
ax.grid(axis='x', color='#ececec', zorder=0); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('fig_all_endpoints.png')
plt.close(fig)

# ---------- LD50 arms: GNN tier + independent tier on one axis ----------
parts = []
for f in ('results/acute_oral_ld50_baseline.csv', 'results/acute_oral_ld50_tiers.csv'):
    if os.path.exists(f):
        parts.append(pd.read_csv(f))
l = pd.concat(parts, ignore_index=True)
lf = l[(l.track == 'leak_free') & (l.subset == 'all')]
g = (lf.groupby('model')
       .agg(rmse=('rmse', 'mean'), sd=('rmse', 'std'), r2=('r2', 'mean'), n=('rmse', 'size'))
       .reset_index().sort_values('rmse'))
g = g.head(10).iloc[::-1]

fig, ax = plt.subplots(figsize=(8.2, 6.2))
y = np.arange(len(g))
cols = [SAND if str(m).startswith('claude') else TEAL for m in g.model]
ax.barh(y, g.rmse, xerr=g.sd.fillna(0), color=cols, height=0.62,
        error_kw=dict(ecolor='#444444', capsize=4, lw=1.4), zorder=3)
ax.set_yticks(y); ax.set_yticklabels(g.model)
pub = 0.47
ax.axvline(pub, color=RUST, lw=2.4, ls='--', zorder=4)
ax.text(pub, len(g) - 0.3, '  published 0.47', color=RUST, fontsize=16, va='top', ha='left')
ax.set_xlabel('RMSE, log$_{10}$ mg/kg  (lower better)')
ax.set_xlim(0, float(g.rmse.max()) * 1.22)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=SAND, label='Classical'), Patch(color=TEAL, label='Graph net')],
          loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2)
ax.grid(axis='x', color='#ececec', zorder=0); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('fig_ld50_arms.png')
plt.close(fig)

print('=== margin over control, in spread units (>1 = real win) ===')
print(both[['tier', 'name', 'ours_leak_free_rmse', 'control_rmse', 'control_sd',
            'margin', 'best_family', 'beats_control']].to_string(index=False))
print()
for tier in ('all', 'fluorinated'):
    t = both[both.tier == tier]
    print('%s: beats_control True = %d of %d' % (tier, int((t.beats_control == True).sum()), len(t)))
print()
print(g.iloc[::-1].to_string(index=False))
print('saved fig_all_endpoints.png, fig_ld50_arms.png')
