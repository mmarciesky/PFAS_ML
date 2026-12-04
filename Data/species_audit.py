import pandas as pd, numpy as np, os
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
D=r"C:\Users\nateb\Documents\ML\Data"
m=pd.read_csv(os.path.join(D,"main_table.csv"), low_memory=False)
p=pd.read_csv(os.path.join(D,"ALL_PFAS_Pipeline_2.csv"), low_memory=False)
b=pd.read_csv(os.path.join(D,"BDE_Table.csv"), low_memory=False)
print("main_table cols:", list(m.columns))
print(f"\nmain_table {len(m)} rows | pipeline {len(p)} rows | difference {len(p)-len(m)}")
print("pipeline Charge counts:", dict(p.Charge.value_counts()))

print("\n=== main_table: species cross-tab ===")
for cols in [["protonation_state","is_radical"],
             ["protonation_state","excess_charge"],
             ["is_radical","is_open_shell"] ]:
    cols=[c for c in cols if c in m.columns]
    if len(cols)==2:
        print(f"\n{cols[0]} x {cols[1]}:")
        print(pd.crosstab(m[cols[0]], m[cols[1]]).to_string())
for c in ["formal_charge","total_charge","excess_charge","n_radical_electrons"]:
    if c in m.columns: print(f"\n{c}: {dict(m[c].value_counts(dropna=False).head(6))}")

print("\n=== does the BDE table identify fragments? ===")
print("BDE_Table cols:", list(b.columns))
par=set(b.Parent_SMILES.dropna().astype(str))
fr =set(b.Frag1_SMILES.dropna().astype(str))|set(b.Frag2_SMILES.dropna().astype(str))
print(f"BDE parents: {len(par)} unique | BDE fragments: {len(fr)} unique")

def canon(s):
    try:
        mol=Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(mol) if mol else None
    except Exception: return None
parC={canon(s) for s in par}-{None}
frC ={canon(s) for s in fr}-{None}
sm = "canonical_smiles" if "canonical_smiles" in m.columns else "Smiles"
m["_c"]=[canon(s) for s in m[sm]]
mset=set(m["_c"].dropna())
print(f"\nmain_table unique canonical: {len(mset)}")
print(f"  also a BDE PARENT   : {len(mset & parC)}")
print(f"  also a BDE FRAGMENT : {len(mset & frC)}")
print(f"  neither             : {len(mset - parC - frC)}")
print(f"  BOTH parent and frag: {len(mset & parC & frC)}")

print("\n=== are charged FRAGMENTS present (heterolytic)? ===")
def chg(s):
    mol=Chem.MolFromSmiles(s) if isinstance(s,str) else None
    return None if mol is None else Chem.GetFormalCharge(mol)
def rad(s):
    mol=Chem.MolFromSmiles(s) if isinstance(s,str) else None
    return None if mol is None else sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
fl=pd.DataFrame({"smi":sorted(fr)})
fl["charge"]=[chg(s) for s in fl.smi]; fl["radicals"]=[rad(s) for s in fl.smi]
print("fragment charge distribution:", dict(fl.charge.value_counts(dropna=False)))
print("fragment radical-electron distribution:", dict(fl.radicals.value_counts(dropna=False).head(5)))
print("\n  -> charged fragments (heterolytic):", int((fl.charge.fillna(0)!=0).sum()))
print("  -> neutral radicals (homolytic)   :", int(((fl.charge.fillna(0)==0)&(fl.radicals.fillna(0)>0)).sum()))
print("  -> neutral closed-shell           :", int(((fl.charge.fillna(0)==0)&(fl.radicals.fillna(0)==0)).sum()))

print("\n=== main_table rows that are closed-shell (candidate PARENTS) ===")
if "is_radical" in m.columns:
    cs=m[m.is_radical==False]
    print(f"closed-shell rows: {len(cs)} | unique molecules: {cs['_c'].nunique()}")
    print("  by protonation_state:", dict(cs.protonation_state.value_counts(dropna=False)))
    print("  by solvent:", dict(cs.Solvent.value_counts(dropna=False)))
    print("\n  of those closed-shell molecules:")
    csset=set(cs["_c"].dropna())
    print(f"    appear as a BDE fragment: {len(csset & frC)}   <-- would be wrongly kept as parents")
    print(f"    appear as a BDE parent  : {len(csset & parC)}")
    for c in ["oxidation_potential_V_vs_SHE","reduction_potential_V_vs_SHE","logKow","logKaw",
              "dipole_moment_debye","homo_lumo_gap_eV"]:
        if c in cs.columns:
            print(f"    {c:32} {cs[c].notna().sum():5d} non-null rows / {len(cs)}")
