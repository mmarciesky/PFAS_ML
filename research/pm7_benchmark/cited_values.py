"""
cited_values.py -- the published numbers, and only the ones that were checked.

Every entry here was read out of the primary source, not recalled. Where a
number that the brief suggested could NOT be found in the source, it is listed
under UNVERIFIED and is not used anywhere in the analysis.

Primary source for all PM7 entries:
    Stewart JJP. Optimization of parameters for semiempirical methods VI: more
    modifications to the NDDO approximations and re-optimization of parameters.
    J Mol Model. 2013;19(1):1-32. doi:10.1007/s00894-012-1667-x
    Open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC3536963

These are CITED values on GENERAL chemistry. They are a sanity check on the
measurement, never a substitute for it. Everything that matters in this
analysis is measured on Nate's own table.
"""

VERIFIED = {
    "pm7_dipole_aue_D": dict(
        value=1.08, unit="D",
        what="average unsigned error in dipole moment, PM7",
        where="Results, 'average unsigned errors' paragraph",
        note="PM6 is 0.82 D. Stewart calls the PM7 result disappointing and "
             "attributes it to reduced emphasis on electronic properties."),
    "pm6_dipole_aue_D": dict(
        value=0.82, unit="D",
        what="average unsigned error in dipole moment, PM6",
        where="Results, same paragraph", note=""),
    "pm7_hof_simple_organics_kcal": dict(
        value=4.01, unit="kcal/mol",
        what="average unsigned error in heat of formation, all simple organics "
             "(n = 1366), PM7",
        where="Table 1",
        note="PM6 is 4.42 kcal/mol on the same set."),
    "pm7_hof_HCF_kcal": dict(
        value=4.66, unit="kcal/mol",
        what="average unsigned error in heat of formation for compounds of H, "
             "C and F only, PM7",
        where="Table 1",
        note="PM6 is 3.91 kcal/mol. PM7 is WORSE than its predecessor on "
             "fluorine-containing compounds -- a published statement that "
             "fluorine is where this family of methods struggles."),
    "pm7_bondlength_HCF_angstrom": dict(
        value=0.026, unit="angstrom",
        what="average unsigned error in bond length for compounds of H, C and "
             "F only, PM7",
        where="Table 3",
        note="PM6 is 0.017 A. Again PM7 is worse on fluorine."),
}

UNVERIFIED = {
    "pm7_hof_organics_5.5_kcal":
        "A figure of about 5.5 kcal/mol for PM7 heats of formation on organics "
        "could NOT be found in Stewart 2013. The table gives 4.01 kcal/mol for "
        "simple organics, 8.5 for organic solids and 12.03 for all compounds. "
        "The 5.5 figure is therefore not used.",
    "pm7_hof_outliers_above_30_kcal":
        "A statement that individual PM7 outliers exceed +30 kcal/mol for "
        "uncommon bonding could not be confirmed in the source. The paper does "
        "report a median unsigned error of 10.77 kcal/mol for PM7 on solids. "
        "The +30 figure is not used.",
    "abde12_semiempirical_7.32_kcal":
        "A figure of about 7.32 kcal/mol for the best semiempirical methods on "
        "the ABDE12 bond-dissociation set could not be verified by search. It "
        "is NOT used. The bond dissociation noise quoted in this notebook is "
        "measured on Nate's own molecules instead, which is the stronger "
        "number anyway.",
}


def table():
    import pandas as pd
    rows = [dict(key=k, value=v["value"], unit=v["unit"], quantity=v["what"],
                 location=v["where"], note=v["note"])
            for k, v in VERIFIED.items()]
    return pd.DataFrame(rows)
