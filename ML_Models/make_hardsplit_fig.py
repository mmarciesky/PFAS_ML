"""The figure the campaign demands: every apparent advantage on the shipped
split, next to the same endpoint under cluster-out. Gap of the best arm over
the structure-only control, in spread units."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = r'C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds'
os.chdir(R)

plt.rcParams.update({
    'font.size': 17, 'axes.labelsize': 19, 'axes.titlesize': 18,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 16,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 200,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})
TEAL, RUST, GREY = '#1f6f8b', '#b4561f', '#9a9a9a'

NICE = {
    'boiling_point': 'Boiling point', 'melting_point': 'Melting point',
    'vapour_pressure': 'Vapour pressure', 'water_solubility': 'Water solubility',
    'fraction_unbound': 'Fraction unbound', 'hlm_clearance': 'HLM clearance',
    'rlm_clearance': 'RLM clearance', 'ppb_human': 'Plasma binding, human',
    'ppb_rat': 'Plasma binding, rat', 'mdr1_efflux': 'MDR1 efflux',
    'solubility_ph68': 'Solubility pH 6.8', 'radiative_efficiency': 'Radiative efficiency',
}

# ---- shipped split (the easy one), fluorinated tier ----
b = pd.read_csv('baseline/BASELINE_TABLE.csv')
b = b[b.tier == 'fluorinated'].copy()
# Pool the two spreads in quadrature. This is the stricter and more correct
# test for a difference of two means than max(sd), and it is the rule the
# campaign's own verdict column uses -- both panels must use the same one.
def pooled(a, c):
    s = np.sqrt(np.square(a.fillna(0).values) + np.square(c.fillna(0).values))
    return np.where(s <= 0, np.nan, s)


sd_ship = pooled(b.ours_leak_free_sd, b.control_sd)
b['gap_ship'] = (b.control_rmse.values - b.ours_leak_free_rmse.values) / sd_ship

# ---- cluster-out (the hard one): best arm vs the plain-gnn control ----
c = pd.read_csv('campaign26/CLUSTEROUT_TABLE.csv')
sd_co = pooled(c.gnn_best_rmse_sd, c.control_gnn_rmse_sd)
c['gap_co'] = (c.control_gnn_rmse.values - c.gnn_best_rmse.values) / sd_co
# cross-check against the campaign's own verdict column
chk = c[['endpoint', 'gap_co', 'gnn_best_beats_control']].copy()
chk['mine'] = np.where(chk.gap_co >= 1.0, 'win', 'not a win')
bad = chk[(chk.mine == 'win') & (chk.gnn_best_beats_control != 'win')]
print('rows where my rule disagrees with the campaign verdict:', len(bad))
if len(bad):
    print(bad.to_string(index=False))

m = (c[['endpoint', 'gap_co']]
     .merge(b[['endpoint', 'gap_ship']], on='endpoint', how='left'))
m['name'] = m.endpoint.map(NICE).fillna(m.endpoint)
m = m.sort_values('gap_ship', ascending=True)

fig, ax = plt.subplots(figsize=(8.6, 6.6))
y = np.arange(len(m))
h = 0.37
ax.barh(y + h / 2, m.gap_ship.fillna(0), height=h, color=GREY, zorder=3,
        label='Shipped split (the easy one)')
ax.barh(y - h / 2, m.gap_co.fillna(0), height=h, color=TEAL, zorder=3,
        label='Cluster-out (the honest one)')
ax.axvline(1.0, color=RUST, lw=2.2, ls='--', zorder=4)
ax.axvline(0, color='#555555', lw=1.1, zorder=4)
ax.set_yticks(y); ax.set_yticklabels(m.name)
ax.set_xlabel('Gap over control, in spread units')
ax.text(1.0, len(m) - 0.3, '  a real win', color=RUST, fontsize=16,
        va='top', ha='left')
ax.legend(loc='lower right')
ax.grid(axis='x', color='#ececec', zorder=0); ax.set_axisbelow(True)
n_co = int((m.gap_co >= 1.0).sum())
ax.set_title('Cluster-out wins: %d of %d' % (n_co, len(m)), loc='left', pad=12)
fig.tight_layout()
out = r'C:\Users\nateb\Documents\ML\ML_Models\fig_hardsplit.png'
fig.savefig(out)
plt.close(fig)

print(m[['name', 'gap_ship', 'gap_co']].to_string(index=False))
print()
print('shipped-split gaps >= 1 SD :', int((m.gap_ship >= 1.0).sum()), 'of', len(m))
print('cluster-out  gaps >= 1 SD :', n_co, 'of', len(m))
print('saved', out)
