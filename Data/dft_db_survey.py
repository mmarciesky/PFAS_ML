import pandas as pd, numpy as np, os
D=r"C:\Users\nateb\Documents\ML\Data"
def survey(f, idcol=None, extra=()):
    p=os.path.join(D,f)
    if not os.path.exists(p): print(f"{f}: missing"); return None
    d=pd.read_csv(p, low_memory=False)
    print(f"\n=== {f}  {d.shape[0]} rows x {d.shape[1]} cols")
    for c in ("Smiles","SMILES","Inchikey","Molecule"):
        if c in d.columns: print(f"   unique {c}: {d[c].nunique()}")
    for c in ("Solvent","Charge","protonation_state","Method","Radical","is_radical","headgroup"):
        if c in d.columns:
            vc=d[c].value_counts(dropna=False).head(6)
            print(f"   {c}: {dict(vc)}")
    for c in extra:
        if c in d.columns:
            n=d[c].notna().sum()
            print(f"   {c}: {n} non-null ({100*n/len(d):.1f}%)")
    return d
survey("ALL_PFAS_Pipeline_2.csv", extra=("Dipole Moment (Debye)","HOMO-LUMO (Eh (alpha,beta))","XYZ","Gibbs_Free_Energy (Eh)"))
m=survey("main_table.csv", extra=("dipole_moment_debye","homo_lumo_gap_eV","oxidation_potential_V_vs_SHE",
                                  "reduction_potential_V_vs_SHE","logKow","logKaw","n_F"))
survey("Neutral_table_full.csv", extra=("IP","EA","Enthalpy","ZPE","XYZ","Spin Contamination"))
survey("Anion_table_full.csv", extra=("IP","EA"))
if m is not None:
    print("\n=== main_table.csv: per-property coverage by UNIQUE MOLECULE ===")
    sm = "canonical_smiles" if "canonical_smiles" in m.columns else "Smiles"
    tot = m[sm].nunique()
    print(f"   unique canonical structures: {tot}")
    for c in ["dipole_moment_debye","homo_lumo_gap_eV","oxidation_potential_V_vs_SHE",
              "reduction_potential_V_vs_SHE","logKow","logKaw"]:
        if c in m.columns:
            n = m.loc[m[c].notna(), sm].nunique()
            print(f"   {c:32} {n:6d} molecules  ({100*n/tot:5.1f}%)")
    both = m.loc[m[[c for c in ['dipole_moment_debye','homo_lumo_gap_eV','oxidation_potential_V_vs_SHE',
                                'reduction_potential_V_vs_SHE','logKow','logKaw'] if c in m.columns]].notna().all(1), sm].nunique()
    print(f"   {'ALL SIX present':32} {both:6d} molecules  ({100*both/tot:5.1f}%)")
