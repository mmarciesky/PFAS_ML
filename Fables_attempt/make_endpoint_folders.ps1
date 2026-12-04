$ErrorActionPreference = 'Continue'
$root = 'C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data'
New-Item -ItemType Directory -Force -Path $root | Out-Null

# One folder per TIER 1 endpoint. Short slugs, grouped by domain prefix.
$folders = @(
 'T1_phys_melting_point',
 'T1_phys_boiling_point',
 'T1_phys_vapour_pressure',
 'T1_phys_water_solubility',
 'T1_bio_HLM_clearance',
 'T1_bio_RLM_clearance',
 'T1_bio_acute_oral_LD50',
 'T1_bio_plasma_protein_binding_human',
 'T1_bio_plasma_protein_binding_rat',
 'T1_bio_MDR1_efflux',
 'T1_bio_solubility_pH68',
 'T1_bio_fraction_unbound',
 'T1_bio_thyroid_in_vitro',
 'T1_env_atmospheric_OH_rate',
 'T1_env_radiative_efficiency_GWP',
 '_models_and_papers',
 '_agent_reports'
)
foreach ($f in $folders) {
  $p = Join-Path $root $f
  New-Item -ItemType Directory -Force -Path $p | Out-Null
  New-Item -ItemType Directory -Force -Path (Join-Path $p 'data')   | Out-Null
  New-Item -ItemType Directory -Force -Path (Join-Path $p 'papers') | Out-Null
  "created: " + $f
}
"--- tree ---"
Get-ChildItem $root -Directory | Select-Object -ExpandProperty Name
"DONE: " + $root
