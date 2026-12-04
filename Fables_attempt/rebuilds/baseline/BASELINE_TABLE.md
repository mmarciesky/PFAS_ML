# Baseline table

Every RMSE is the mean over seeds, with the seed spread beside it.
`beats_control` and `beats_published` require the gap to exceed that
spread, so they are deliberately hard to satisfy.

## fluorinated tier

| endpoint | n | best arm | from | ours (leak-free) | control `gnn` | ours (as shipped) | published | beats control | beats published |
|---|---|---|---|---|---|---|---|---|---|
| boiling_point | 115 | `gnn+bde` | GNN | 14.7 ± 1.18 | 15.08 ± 0.525 | 14.7 | 22.08 | no | - |
| melting_point | 149 | `claude_xgb` | independent | 38.99 | 39.59 ± 1.28 | 39.95 | 52.27 | no | - |
| vapour_pressure | 50 | `claude_xgb` | independent | 1.044 | 1.23 ± 0.0496 | 1.044 | 1 | yes | - |
| water_solubility | 53 | `claude_xgb` | independent | 0.8803 | 0.924 ± 0.0853 | 0.8803 | 0.86 | no | - |
| fraction_unbound | 151 | `claude_blend` | independent | 0.4735 | 0.4873 ± 0.0161 | 0.4735 | nan | no | - |
| hlm_clearance | 113 | `gnn+pre(patents)` | GNN | 0.4865 ± 0.0089 | 0.5094 ± 0.028 | 0.4865 | nan | no | - |
| rlm_clearance | 113 | `gnn+bde` | GNN | 0.475 ± 0.012 | 0.4824 ± 0.033 | 0.475 | nan | no | - |
| ppb_human | 112 | `claude_blend` | independent | 0.418 | 0.4318 ± 0.0226 | 0.4166 | nan | no | - |
| ppb_rat | 48 | `claude_blend` | independent | 0.4249 | 0.5251 ± 0.0282 | 0.4212 | nan | yes | - |
| mdr1_efflux | 97 | `claude_xgb` | independent | 0.4628 | 0.5069 ± 0.0305 | 0.4628 | nan | yes | - |
| solubility_ph68 | 68 | `gnn+pre(bde)` | GNN | 0.5931 ± 0.0195 | 0.6767 ± 0.0277 | 0.5931 | nan | yes | - |
| acute_oral_ld50 | 139 | `claude_blend` | independent | 0.6483 | 0.6987 ± 0.0258 | 0.6383 | 0.47 | yes | - |
| thyroid_in_vitro | 20 | `gnn+bde+pre(patents,frozen)` | GNN | 0.5742 ± 0.0316 | 0.5922 ± 0.0562 | 0.5742 | nan | no | - |
| radiative_efficiency | 52 | `gnn+bdescalars` | GNN | 0.0996 ± 0.0055 | 0.1018 ± 0.0045 | 0.0996 | 0.05 | no | - |

## all tier

| endpoint | n | best arm | from | ours (leak-free) | control `gnn` | ours (as shipped) | published | beats control | beats published |
|---|---|---|---|---|---|---|---|---|---|
| boiling_point | 1358 | `gnn+bde` | GNN | 14.39 ± 0.192 | 14.45 ± 0.322 | 14.39 | 22.08 | no | yes |
| melting_point | 2147 | `claude_blend` | independent | 40.6 | 42.23 ± 0.916 | 41.91 | 52.27 | yes | yes |
| vapour_pressure | 679 | `claude_xgb` | independent | 0.9155 | 1.121 ± 0.0286 | 0.9155 | 1 | yes | yes |
| water_solubility | 1058 | `claude_blend` | independent | 0.7271 | 0.742 ± 0.0227 | 0.7268 | 0.86 | no | yes |
| fraction_unbound | 807 | `claude_blend` | independent | 0.4844 | 0.4982 ± 0.0167 | 0.4844 | nan | no | - |
| hlm_clearance | 618 | `claude_blend` | independent | 0.4479 | 0.4768 ± 0.015 | 0.4479 | nan | yes | - |
| rlm_clearance | 611 | `gnn` | GNN | 0.5123 ± 0.012 | 0.5123 ± 0.012 | 0.5123 | nan | - | - |
| ppb_human | 359 | `claude_blend` | independent | 0.4603 | 0.4737 ± 0.011 | 0.4586 | nan | yes | - |
| ppb_rat | 172 | `claude_blend` | independent | 0.4954 | 0.5638 ± 0.0121 | 0.5034 | nan | yes | - |
| mdr1_efflux | 528 | `claude_xgb` | independent | 0.4345 | 0.4434 ± 0.0212 | 0.4343 | nan | no | - |
| solubility_ph68 | 435 | `gnn+pre(bde)` | GNN | 0.5777 ± 0.0222 | 0.604 ± 0.0183 | 0.5777 | nan | yes | - |
| acute_oral_ld50 | 1985 | `claude_blend` | independent | 0.5488 | 0.6009 ± 0.012 | 0.539 | 0.47 | yes | no |
| thyroid_in_vitro | 20 | `gnn+bde+pre(patents,frozen)` | GNN | 0.5742 ± 0.0316 | 0.5922 ± 0.0562 | 0.5742 | nan | no | - |
| radiative_efficiency | 121 | `gnn+bdescalars` | GNN | 0.0676 ± 0.0037 | 0.0691 ± 0.0031 | 0.0676 | 0.05 | no | no |

## run>=4 (PFAS) tier

| endpoint | n | best arm | from | ours (leak-free) | control `gnn` | ours (as shipped) | published | beats control | beats published |
|---|---|---|---|---|---|---|---|---|---|
| boiling_point | 15 | `claude_ridge` | independent | 13.89 | 19.9 ± 2.63 | 13.89 | 22.08 | yes | - |
| melting_point | 5 | `gnn+pre(patents)` | GNN | 33.73 ± 2.72 | 40.6 ± 6.64 | 33.73 | 52.27 | yes | - |
| vapour_pressure | 4 | `claude_svr` | independent | 0.8818 | 2.208 ± 0.194 | 0.8818 | 1 | yes | - |
| fraction_unbound | 3 | `claude_ridge` | independent | 0.177 | 0.305 ± 0.106 | 0.177 | nan | yes | - |
| acute_oral_ld50 | 3 | `claude_xgb` | independent | 0.1414 | 0.3488 ± 0.13 | 0.1475 | 0.47 | yes | - |
| thyroid_in_vitro | 15 | `gnn+bde+pre(patents,frozen)` | GNN | 0.4776 ± 0.0281 | 0.5158 ± 0.0493 | 0.4776 | nan | no | - |
| radiative_efficiency | 10 | `gnn+bdescalars` | GNN | 0.1431 ± 0.0278 | 0.1532 ± 0.0218 | 0.1431 | 0.05 | no | - |
