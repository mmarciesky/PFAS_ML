"""Rebuild the 50-molecule DFT batch under the C10 chain cap, and draw the
two benchmarking figures for the Carla deck."""
import io, os, glob, pathlib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

# ---------------------------------------------------------------- chain length
def longest_pf_run(smiles):
    """Longest chain of consecutive carbons each bearing >=2 F (CF2/CF3)."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    pf = set()
    for a in m.GetAtoms():
        if a.GetSymbol() != 'C':
            continue
        nf = sum(1 for n in a.GetNeighbors() if n.GetSymbol() == 'F')
        if nf >= 2:
            pf.add(a.GetIdx())
    if not pf:
        return 0
    best = 0
    for start in pf:                      # longest simple path within pf
        stack = [(start, {start})]
        while stack:
            cur, seen = stack.pop()
            best = max(best, len(seen))
            for nb in m.GetAtomWithIdx(cur).GetNeighbors():
                j = nb.GetIdx()
                if j in pf and j not in seen:
                    stack.append((j, seen | {j}))
    return best


def n_carbon(smiles):
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else sum(1 for a in m.GetAtoms() if a.GetSymbol() == 'C')


# ------------------------------------------------------- rebuild the 50 batch
def skel(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return None
    for a in m.GetAtoms():
        if a.GetFormalCharge() != 0 and a.GetSymbol() in ('O', 'N', 'S'):
            a.SetFormalCharge(0); a.SetNoImplicit(False); a.SetNumExplicitHs(0)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return Chem.MolToSmiles(Chem.RemoveHs(m))


pref = pd.read_csv('experimental_reference_preferred.csv')
part = pd.read_csv('data/MY_DFT_Partition_Coefficents.csv')
main = pd.read_csv(r'C:\Users\nateb\Documents\ML\Data\main_table.csv', low_memory=False)
smc = 'canonical_smiles' if 'canonical_smiles' in main.columns else 'Smiles'

have_key = set(part.Inchikey) | set(main.Inchikey)
have_skel = {x for x in (skel(s) for s in list(part.Smiles) + list(main[smc])) if x}

exp = pref[pref.tier.isin(['primary', 'disputed'])].copy()
exp['skl'] = [skel(s) for s in exp.smiles]
exp['have'] = exp.inchikey.isin(have_key) | exp.skl.isin(have_skel)
miss = exp[~exp.have].copy()

g = (miss.groupby('skl')
     .agg(smiles=('smiles', 'first'), abbrev=('abbrev', 'first'), klass=('klass', 'first'),
          heavy_atoms=('heavy_atoms', 'first'), n_F=('n_F', 'first'),
          props=('prop', lambda s: '+'.join(sorted(set(s)))),
          n_exp_values=('prop', 'size'))
     .reset_index())
g['pf_run'] = [longest_pf_run(s) for s in g.smiles]
g['n_C'] = [n_carbon(s) for s in g.smiles]
g['runnable'] = (g.pf_run <= 10) & (g.heavy_atoms <= 31)

dropped = g[(g.klass == 'PFAS') & (~g.runnable)]
pfas = g[(g.klass == 'PFAS') & g.runnable].sort_values(
    ['n_exp_values', 'n_F'], ascending=[False, False])
fl = g[(g.klass != 'PFAS') & g.runnable & (g.heavy_atoms <= 20)].sort_values(
    ['n_F', 'heavy_atoms'], ascending=[False, True])

sel = pd.concat([pfas, fl.head(max(0, 50 - len(pfas)))], ignore_index=True)
sel['rank'] = range(1, len(sel) + 1)
cols = ['rank', 'smiles', 'abbrev', 'klass', 'props', 'n_exp_values',
        'heavy_atoms', 'n_C', 'n_F', 'pf_run']
sel[cols].to_csv('dft_run_batch50.csv', index=False)

log = []
log.append('BATCH REBUILT under pf_run<=10 and heavy_atoms<=31')
log.append('  selected            : %d  (PFAS %d, fluorinated %d)'
           % (len(sel), (sel.klass == 'PFAS').sum(), (sel.klass != 'PFAS').sum()))
log.append('  experimental values : %d' % int(sel.n_exp_values.sum()))
log.append('  by property         : %s' % dict(sel.props.value_counts()))
log.append('  longest pf run      : %d   max heavy atoms: %d'
           % (sel.pf_run.max(), sel.heavy_atoms.max()))
log.append('  PFAS dropped over cap: %s'
           % ', '.join('%s(C%d,run%d)' % (r.abbrev, r.n_C, r.pf_run)
                       for _, r in dropped.iterrows()))

# ------------------------------------------------------------------- figures
import glob as _glob
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _hf = [f for q in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + q + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK)]
    exec(pathlib.Path(max(_hf, key=os.path.getctime)).read_text(encoding="utf-8"))
except Exception:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

apply_figure_style(frame='open', sizes=(22, 19, 17))

d = pd.read_csv('parity_by_smiles.csv')
d['strong_acid'] = d.strong_acid.fillna(False)
keep = d[~d.strong_acid]

OURS, COSMO, GREY = '#1f4e79', '#c0504d', '#8c8c8c'


def stats(e, p):
    e, p = np.asarray(e, float), np.asarray(p, float)
    mae = np.abs(p - e).mean()
    rmse = np.sqrt(((p - e) ** 2).mean())
    r2 = 1 - ((p - e) ** 2).sum() / ((e - e.mean()) ** 2).sum()
    sl = np.polyfit(e, p, 1)[0]
    return mae, rmse, r2, sl


# ===== FIGURE 1 : logKow, ours vs COSMO-RS on the shared rows =====
fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))

ax = axes[0]
s = keep[keep.prop == 'logKow'].dropna(subset=['value', 'dft'])
pf = s[s.klass == 'PFAS']
fo = s[s.klass != 'PFAS']
lim = [min(s.value.min(), s.dft.min()) - 0.6, max(s.value.max(), s.dft.max()) + 0.6]
ax.plot(lim, lim, color=GREY, lw=1.2, zorder=1)
ax.scatter(fo.value, fo.dft, s=46, facecolor='none', edgecolor=OURS, lw=1.4,
           label='Fluorinated (n=%d)' % len(fo), zorder=3)
ax.scatter(pf.value, pf.dft, s=58, color=OURS, label='PFAS (n=%d)' % len(pf), zorder=4)
m, r, r2, sl = stats(s.value, s.dft)
xs = np.linspace(*lim, 50)
b = np.polyfit(s.value, s.dft, 1)
ax.plot(xs, np.polyval(b, xs), color=OURS, lw=1.6, ls='--', zorder=2)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Experimental log$K_{ow}$')
ax.set_ylabel('DFT log$K_{ow}$')
ax.set_title('log$K_{ow}$: n=%d, MAE %.2f, slope %.2f' % (len(s), m, sl))
ax.legend(loc='upper left')

ax = axes[1]
s2 = keep[keep.prop == 'logKow'].dropna(subset=['value', 'dft', 'cosmo'])
lim2 = [min(s2.value.min(), s2.dft.min(), s2.cosmo.min()) - 0.6,
        max(s2.value.max(), s2.dft.max(), s2.cosmo.max()) + 0.6]
ax.plot(lim2, lim2, color=GREY, lw=1.2, zorder=1)
mo, ro, r2o, slo = stats(s2.value, s2.dft)
mc, rc, r2c, slc = stats(s2.value, s2.cosmo)
ax.scatter(s2.value, s2.dft, s=58, color=OURS,
           label='Our DFT  MAE %.2f' % mo, zorder=4)
ax.scatter(s2.value, s2.cosmo, s=58, marker='s', color=COSMO,
           label='COSMO-RS  MAE %.2f' % mc, zorder=3)
ax.set_xlim(lim2); ax.set_ylim(lim2)
ax.set_xlabel('Experimental log$K_{ow}$')
ax.set_ylabel('Predicted log$K_{ow}$')
ax.set_title('Head-to-head on the same %d molecules' % len(s2))
ax.legend(loc='upper left')

fig.tight_layout()
fig.savefig('fig_logKow_benchmark.png', dpi=200)
chk1 = render_check(fig, final_width_in=13.0, min_pt=17)
plt.close(fig)

# ===== FIGURE 2 : logKaw + the compression diagnostic =====
fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))

ax = axes[0]
s = keep[keep.prop == 'logKaw'].dropna(subset=['value', 'dft'])
sc = keep[keep.prop == 'logKaw'].dropna(subset=['value', 'dft', 'cosmo'])
sa = d[d.strong_acid & (d.prop == 'logKaw')].dropna(subset=['value', 'dft'])
lim = [-4.5, 2.0]
ax.plot(lim, lim, color=GREY, lw=1.2, zorder=1)
m, r, r2, sl = stats(s.value, s.dft)
mc, rc, r2c, slc = stats(sc.value, sc.cosmo)
ax.scatter(s.value, s.dft, s=62, color=OURS,
           label='Our DFT  MAE %.2f (n=%d)' % (m, len(s)), zorder=4)
ax.scatter(sc.value, sc.cosmo, s=58, marker='s', color=COSMO,
           label='COSMO-RS  MAE %.2f' % mc, zorder=3)
# place labels so that near-coincident points do not collide
pts = list(s[['value', 'dft', 'abbrev']].itertuples(index=False))
placed = []
for xv, yv, name in pts:
    opts = [(8, -4), (8, 10), (-8, -14), (-8, 12), (8, -18)]
    for dx, dy in opts:
        cand = (xv + dx * 0.012, yv + dy * 0.012)
        if all(abs(cand[0] - px) > 0.45 or abs(cand[1] - py) > 0.30
               for px, py in placed):
            break
    placed.append(cand)
    ax.annotate(name, (xv, yv), textcoords='offset points',
                xytext=(dx, dy), fontsize=13, color='#333333',
                ha='left' if dx > 0 else 'right')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Experimental log$K_{aw}$')
ax.set_ylabel('Predicted log$K_{aw}$')
ax.set_title('log$K_{aw}$: only %d usable points' % len(s))
ax.legend(loc='upper left')

ax = axes[1]
sk = keep[keep.prop == 'logKow'].dropna(subset=['value', 'dft'])
ax.axhline(0, color=GREY, lw=1.2)
ax.scatter(sk.value, sk.dft - sk.value, s=46, facecolor='none',
           edgecolor=OURS, lw=1.4, zorder=3)
bb = np.polyfit(sk.value, sk.dft - sk.value, 1)
xs = np.linspace(sk.value.min() - 0.3, sk.value.max() + 0.3, 50)
ax.plot(xs, np.polyval(bb, xs), color=COSMO, lw=2.0, zorder=4)
ax.set_xlabel('Experimental log$K_{ow}$')
ax.set_ylabel('DFT  -  experimental')
ax.set_title('Residual trend: slope %.2f means range compression' % bb[0])
goodness_arrow(ax, 'zero = unbiased', loc='lower left', axis='y')

fig.tight_layout()
fig.savefig('fig_logKaw_and_compression.png', dpi=200)
chk2 = render_check(fig, final_width_in=13.0, min_pt=17)
plt.close(fig)

log.append('')
log.append('FIGURES: fig_logKow_benchmark.png, fig_logKaw_and_compression.png')
for tag, c in (('fig1', chk1), ('fig2', chk2)):
    log.append('  %s overlaps=%s cut=%s small=%s on_data=%s'
               % (tag, c['overlaps'], c['cut'], c['small'], c['on_data']))
io.open('_out.txt', 'w', encoding='utf-8').write('\n'.join(str(x) for x in log))
print('\n'.join(str(x) for x in log))
