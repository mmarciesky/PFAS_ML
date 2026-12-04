"""Figures sized for a left-hand slide column: one square panel for logKow,
one portrait two-panel stack for logKaw + the compression diagnostic."""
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
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 16,
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'legend.frameon': False, 'savefig.dpi': 200,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})

OURS, COSMO, GREY = '#1f4e79', '#c0504d', '#8c8c8c'

d = pd.read_csv('parity_by_smiles.csv')
d['strong_acid'] = d.strong_acid.fillna(False)
keep = d[~d.strong_acid]


def stats(e, p):
    e, p = np.asarray(e, float), np.asarray(p, float)
    return (np.abs(p - e).mean(), np.sqrt(((p - e) ** 2).mean()),
            np.polyfit(e, p, 1)[0], (p - e).mean())


# ---------- FIGURE A : logKow head-to-head, square ----------
s = keep[keep.prop == 'logKow'].dropna(subset=['value', 'dft', 'cosmo'])
mo, ro, slo, bo = stats(s.value, s.dft)
mc, rc, slc, bc = stats(s.value, s.cosmo)

fig, ax = plt.subplots(figsize=(6.2, 6.2))
lim = [min(s.value.min(), s.dft.min(), s.cosmo.min()) - 0.5,
       max(s.value.max(), s.dft.max(), s.cosmo.max()) + 0.5]
ax.plot(lim, lim, color=GREY, lw=1.3, zorder=1)
ax.scatter(s.value, s.cosmo, s=95, marker='s', color=COSMO,
           label='COSMO-RS   MAE 0.80', zorder=3)
ax.scatter(s.value, s.dft, s=95, color=OURS,
           label='Our DFT       MAE 0.75', zorder=4)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
ax.set_xlabel('Experimental log$K_{ow}$')
ax.set_ylabel('Predicted log$K_{ow}$')
ax.legend(loc='upper left', handletextpad=0.4, borderpad=0.2)
ax.text(0.97, 0.04, 'same 19 molecules\ngrey line = perfect agreement',
        transform=ax.transAxes, ha='right', va='bottom',
        fontsize=15, color='#555555')
fig.tight_layout()
fig.savefig('fig_slide_kow.png')
plt.close(fig)

# ---------- FIGURE B : the compression diagnostic, square ----------
sk = keep[keep.prop == 'logKaw'].dropna(subset=['value', 'dft'])
sc = keep[keep.prop == 'logKaw'].dropna(subset=['value', 'dft', 'cosmo'])
mk, rk, slk, bk = stats(sk.value, sk.dft)
mkc, _, _, _ = stats(sc.value, sc.cosmo)

fig, ax = plt.subplots(figsize=(6.2, 6.2))
sr = keep[keep.prop == 'logKow'].dropna(subset=['value', 'dft'])
res = (sr.dft - sr.value).values
ax.axhline(0, color=GREY, lw=1.3, zorder=1)
ax.scatter(sr.value, res, s=62, facecolor='none', edgecolor=OURS, lw=1.6, zorder=3)
b = np.polyfit(sr.value, res, 1)
xs = np.linspace(sr.value.min() - 0.3, sr.value.max() + 0.3, 50)
ax.plot(xs, np.polyval(b, xs), color=COSMO, lw=3.0, zorder=4)
ax.set_xlabel('Experimental log$K_{ow}$')
ax.set_ylabel('DFT $-$ experimental')
ax.set_ylim(-2.9, 2.5)
ax.text(0.03, 0.96, 'over-predict\nlow partitioners', transform=ax.transAxes,
        ha='left', va='top', fontsize=16, color='#555555')
ax.text(0.97, 0.06, 'under-predict\nhigh partitioners', transform=ax.transAxes,
        ha='right', va='bottom', fontsize=16, color='#555555')
ax.text(0.03, 0.06, 'n = %d\ntrend slope %.2f' % (len(sr), b[0]),
        transform=ax.transAxes, ha='left', va='bottom', fontsize=17,
        color=COSMO, fontweight='bold')
fig.tight_layout()
fig.savefig('fig_slide_kaw.png')
plt.close(fig)

# the eight logKaw molecules, for the table on the slide
tab = sc[['abbrev', 'value', 'dft', 'cosmo']].sort_values('value')
print('--- logKaw table ---')
for _, r in tab.iterrows():
    print('%-10s exp %6.2f   ours %6.2f   cosmo %6.2f' % (r.abbrev, r.value, r.dft, r.cosmo))

print('logKow head-to-head n=%d  ours MAE %.2f RMSE %.2f slope %.2f bias %+.2f'
      % (len(s), mo, ro, slo, bo))
print('                        cosmo MAE %.2f RMSE %.2f slope %.2f bias %+.2f'
      % (mc, rc, slc, bc))
print('logKaw n=%d ours MAE %.2f slope %.2f  | cosmo MAE %.2f' % (len(sk), mk, slk, mkc))
print('residual slope %.2f' % b[0])
print('saved fig_slide_kow.png, fig_slide_kaw.png')
