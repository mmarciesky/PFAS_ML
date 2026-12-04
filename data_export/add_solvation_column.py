"""Add an explicit solvation_model column to both the collaborator exports.

Nate confirmed (4 Dec 2026): basis set def2-TZVPD, solvent model SMD.
Gas-phase rows get an empty value, not "SMD", because no solvation model
was applied to them.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

FILES = ['PFAS_BDE_all_bonds_CLEAN_12253rows.csv',
         'PFAS_parent_molecules_features_2833rows.csv']

for f in FILES:
    d = pd.read_csv(f, low_memory=False)
    solv_col = next((c for c in d.columns if c.lower() == 'solvent'), None)
    if solv_col is None:
        print('%-46s NO solvent column - skipped' % f)
        continue

    gas = d[solv_col].astype(str).str.strip().str.lower().eq('gas')
    d['solvation_model'] = ''
    d.loc[~gas, 'solvation_model'] = 'SMD'

    # put it straight after level_of_theory if that exists, else at the end
    cols = [c for c in d.columns if c != 'solvation_model']
    if 'level_of_theory' in cols:
        i = cols.index('level_of_theory') + 1
        cols = cols[:i] + ['solvation_model'] + cols[i:]
    else:
        cols = cols + ['solvation_model']
    d = d[cols]

    d.to_csv(f, index=False, encoding='utf-8')
    counts = d.solvation_model.replace('', '(none, gas phase)').value_counts()
    print('%-46s rows %6d  |  %s' % (f, len(d), dict(counts)))

print('\nlevel_of_theory column unchanged (wB97X-V/def2-TZVPD);')
print('solvation_model now carries SMD for every non-gas row.')
