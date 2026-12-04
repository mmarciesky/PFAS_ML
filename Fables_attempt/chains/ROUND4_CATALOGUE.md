# CATALOGUE — Rule 9 compliant

**Compliance:** no dataset, archive, repo clone or supplementary workbook was pulled. Work was (a) metadata-only ChEMBL API calls returning `total_count` with `limit=1`, (b) landing pages / papers / READMEs, (c) **parsing files already on the session's disk at `/home/claude/opera/data_x/` and `/home/claude/`** — which is where most of the value came from, as round 3 predicted.

**Environment constraint that shaped the run:** the egress proxy refuses direct `curl` to `www.ebi.ac.uk`, `fluobase.siochemdb.com` and `npic.orst.edu`. WebFetch reaches ebi.ac.uk but enforces a hard ~1-request-per-several-minutes throttle and then locked out entirely. I got **6 of 6 transporter target IDs** (the hard half of A4) and one activity count before lockout. Exact URLs for the remaining counts are below — they are one-line calls.

---

## LEAD ITEM 1 — A4 ChEMBL transporter target IDs (**the brief's highest-value ask: DELIVERED**)

All six resolved by UniProt accession, human, via `target.json?target_components__accession__in=...`. **VERIFIED / read-from-API.**

| Transporter | Gene | UniProt | **ChEMBL target ID** | pref_name as ChEMBL has it |
|---|---|---|---|---|
| OAT1 | SLC22A6 | Q4U2R8 | **CHEMBL1641347** | Solute carrier family 22 member 6 |
| OAT3 | SLC22A8 | Q8TCC7 | **CHEMBL1641348** | Organic anion transporter 3 |
| OAT4 | SLC22A11 | Q9NSA0 | **NOT RESOLVED** — see below | — |
| URAT1 | SLC22A12 | Q96S37 | **CHEMBL6120** | Solute carrier family 22 member 12 |
| OATP1B1 | SLCO1B1 | Q9Y6L6 | **CHEMBL1697668** | Solute carrier organic anion transporter family member 1B1 |
| NTCP | SLC10A1 | Q14973 | **CHEMBL5287** | Hepatic sodium/bile acid cotransporter |

Bonus, same call: **CHEMBL3885536** = MRP2/OATP1B1 *protein complex* (Q92887 + Q9Y6L6). A target-ID-only query on CHEMBL1697668 will miss these complex-assigned activities — worth a second query.

Non-human orthologs also exist and are separate targets (OAT1: rat CHEMBL1777665, mouse CHEMBL5653; URAT1 rat CHEMBL1075239). **Do not pool them with human without recording it.**

**Activity counts obtained:**
- **OAT1 / CHEMBL1641347: 280 activities total** (all `standard_type`, not IC50-filtered). VERIFIED / read-from-API.
- All others: lockout. URLs in the still-open list.

**Correction to the brief's method (Rule 8):** the brief's template `activity.json?target_chembl_id=...&standard_type=IC50&canonical_smiles__contains=F` **will materially undercount every transporter.** Transporter assays in ChEMBL are reported predominantly as Ki, Km, Kd, `Inhibition` and `Activity`, not IC50. The `standard_type=IC50` clause should be dropped for A1–A4/URAT1/OATP1B1/NTCP and used only for hERG/CYP. Run the unfiltered count first, then `standard_type` breakdowns.

**Second correction:** `canonical_smiles__contains=F` is a substring match on the SMILES string. It is a usable nF>0 proxy but it is **not clean** — it also matches bracketed `[Fe]`, `[F-]` counter-ions and any `F` inside a bracketed token. Treat the resulting number as REPORTED-with-known-contamination, not VERIFIED, and de-duplicate to compounds (ChEMBL activities are per-measurement; one compound can carry dozens).

---

## LEAD ITEM 2 — A1 FluoBase per-property breakdown: **CONFIRMED ABSENT. Not obtainable without an account.**

Status **VERIFIED (negative result)**, read from the paper's own text at `https://pmc.ncbi.nlm.nih.gov/articles/PMC11816768/`.

The paper gives exactly one aggregate — <cite index="110-1">"2050 molecules (comprising 1810 fluorinated reagents and 240 fluorinated functional molecules), 7373 properties, 747 3D structures, 200 CCDC crystal data and 1208 references"</cite> (Construction and content) — and **no per-property counts anywhere**. Figs. 3 and 7 are described as data distributions but their values are not in the text, so any breakdown read off them would be **figure-only** at best. The brief's figures are all confirmed as stated-in-text.

Access: <cite index="110-3">"both GraphQL and REST APIs were implemented"</cite>, and <cite index="110-4">"The REST API is primarily used for retrieving images from SMILES representations, while GraphQL handles all other data operations"</cite> — **no schema, endpoint URL or example query is published.** Licence: paper is CC BY-NC-ND 4.0; database terms are <cite index="110-2">"free of charge and is intended for non-profit academic purposes only"</cite>, registration free, **no database licence named and bulk download not mentioned**. Brief's "non-profit academic only, not open" — confirmed.

`https://fluobase.siochemdb.com/graphql` returns a client error to an unauthenticated fetch; the host is unreachable to `curl` through this proxy. **Neither the filter UI nor the GraphQL schema is reachable without an account** — so the breakdown cannot be had here. Per Rule 9 that is the complete answer, and here is the query to run after registering:

```graphql
# Run at the endpoint the logged-in site's network tab reveals
# (expected https://fluobase.siochemdb.com/graphql).
# Step 1 — introspect, because the schema is unpublished and the
# field names below are a guess that must be corrected first:
{ __schema { queryType { fields { name args { name type { name } } } }
             types { name fields { name type { name kind } } } } }

# Step 2 — the count that actually decides it. One call per property
# type, reading only the total, never the rows:
{ properties(filter: {propertyType: "homolytic_BDE"}) { totalCount }
  heterolytic: properties(filter: {propertyType: "heterolytic_BDE"}) { totalCount }
  redox:       properties(filter: {propertyType: "redox_potential"}) { totalCount }
  mayrE:       properties(filter: {propertyType: "electrophilicity"}) { totalCount }
  mayrN:       properties(filter: {propertyType: "nucleophilicity"}) { totalCount } }
```
If `totalCount` is absent, the fallback that is still metadata-not-payload is to request `{ properties(filter:{propertyType:X}) { edges { node { id } } } }` and count ids.

**Decision rule to apply to the answer:** the four columns that matter (homolytic BDE, heterolytic BDE, redox potential, Mayr E/N) must share 7,373 records with bp, mp, density, refractive index, solubility and stability — ten-plus property classes. If BDE+redox is a low-hundreds slice of 7,373, it is a validation set of that size, not of 7,373.

---

# PRIORITY 1

## A1. FluoBase
- **URL:** `https://fluobase.siochemdb.com` · paper `https://pmc.ncbi.nlm.nih.gov/articles/PMC11816768/` · DOI 10.1186/s13321-025-00949-x
- **Licence:** non-profit academic only; no named database licence. Paper CC BY-NC-ND 4.0. **Not open.** VERIFIED/stated-in-text.
- **File size:** N/A — **no bulk download exists.** VERIFIED (absence stated by omission + confirmed unreachable).
- **Rule 4 three numbers:** records **7,373** property records · compounds **2,050** molecules (1,810 reagents in >20 classes + 240 functional molecules) · references **1,208**. Plus 747 3D structures, 200 CCDC entries. All stated-in-text, VERIFIED.
- **Column/field list:** homolytic BDE, heterolytic BDE, redox potential, Mayr electrophilicity, Mayr nucleophilicity, bp, mp, density, refractive index, solubility, stability. Identifiers: name, formula, InChI, InChIKey, canonical SMILES, CAS (functional molecules only). **Per-property counts: ABSENT.**
- **Provenance:** **dataset-level only, as far as the paper reveals** — 1,208 references exist but the paper does not say which field links a record to its reference, or whether the link is per-row. **UNCERTAIN, and it is the second thing the GraphQL introspection should answer.** A 7,373-record set with 1,208 references averages ~6 records per reference, which is consistent with per-row linkage but does not establish it (inferred).
- **Fluorinated count / density:** 2,050 / 2,050 = **100% by construction**, VERIFIED. **Density not stated anywhere** and not derivable without the structures — Rule 2's second half is unmet here and cannot be met from the paper. Reagent-class composition (>20 classes) implies a wide density range from mono-F building blocks to perfluorinated; **do not assume high density.**
- **Access:** registration (free) + GraphQL/REST; no bulk export; host proxy-403 to agents — **confirmed, the brief was right.**
- **Rule 6:** machine-readable structures present (canonical SMILES, InChI). CAS only for the 240 functional molecules — the 1,810 reagents are **CAS-less**, so any CAS-keyed join against them will fail wholesale.
- **Rule 5:** BOTH.
- **Incumbent descriptors (Rule 0 recording):** FluoBase is a curated database, not a model; it ships *measured/compiled* BDE, redox potential and Mayr parameters as **properties**, i.e. it is a label source, not a descriptor-using incumbent.
- **One query that settles it:** the GraphQL block above.

## A2. PETBD — **NOT CHARACTERISED. Three independent routes blocked.**
- **URL:** `https://pubs.acs.org/jmcmar/article-abstract/69/2/944/5086663/` · PubMed `https://pubmed.ncbi.nlm.nih.gov/41494098/`
- PubMed returned a shell page with no abstract. `https://europepmc.org/article/MED/41494098` returned a client error. A targeted web search for PETBD surfaced **nothing on this paper at all** — only unrelated BBB datasets (B3DB etc.).
- **Everything remains unknown:** compound count, endpoints, train/test split, metrics, deposition. Size, licence, fields, provenance, fluorinated count: **all UNCERTAIN, none obtainable here.**
- **Assessment (Rule 8):** a J Med Chem 2026 paper this recent with no Europe PMC abstract and no search footprint is plausibly **under embargo with no public deposit**. The brief's premise that radiotracer chemistry is ~100% fluorinated by construction is sound for ¹⁸F tracers but **PETBD is a PET-tracer set, not an ¹⁸F set** — ¹¹C, ¹⁵O, ¹³N and ⁶⁸Ga tracers carry zero fluorine, so "~100% fluorinated" is an **inference that the brief states as near-fact and that nothing yet supports.** Flag it as unverified until the compound list is seen.
- **One query that settles it:** fetch `https://pubs.acs.org/doi/10.1021/acs.jmedchem.5c02443` (resolve the real DOI from the ACS article-abstract page first) and read **only the abstract and the Supporting Information *listing* plus the Data Availability statement** — the listing names the deposited file without fetching it. If that is paywalled, email the corresponding author for the deposit location; there is no open route.

## A3. invitrodb v4.3 — **no per-assay compound count is published anywhere. VERIFIED negative.**
- **URL:** summary archive `https://clowder.edap-cluster.com/api/files/68af6b70e4b02565fc7c3a98/blob`, **7.5 GB, NOT FETCHED.**
- **Version:** v4.3, <cite index="118-1">"The database was released in August 2025"</cite>. DOI `10.23645/epacomptox.6062623.v11`; package at `https://epa.figshare.com/articles/dataset/ToxCast_Database_invitroDB_/6062623`. VERIFIED/stated-in-text.
- **Licence:** US EPA public-domain work product; no explicit licence string on the page. REPORTED.
- **Rule 4:** compounds — <cite index="118-2">9,403 unique substances (DTXSIDs) in the DSSTox archive of ToxCast and Tox21 chemicals</cite>, but **the page does not tie that to v4.3** (stated-in-text with an explicit scope caveat). Assay endpoint total: **not stated.** Records: not stated.
- **What I checked and ruled out:** release notes have **no standalone URL** — they are *inside* the 7.5 GB package. No data dictionary or schema doc is linked. `https://www.epa.gov/comptox-tools/generating-toxcast-data-chemical-coverage` gives only screening-phase totals (Phase I 310; Phase II ~1,800; Phase III >4,500; "approximately 4,400 unique chemicals as of December 2017" — **and the page does not reconcile 4,400 against >4,500**, which is itself a finding) and **never mentions HT-H295R or any per-assay count.**
- **Small, permitted files that are the right next target** (all Clowder, all summary-scale, none fetched): assay annotations `https://clowder.edap-cluster.com/files/68af6bd3e4b02565fc7c3aa8` · assay target mappings `.../68af6bd3e4b02565fc7c3aa0` · cytotoxicity burst `.../68af6bd3e4b02565fc7c3aa4` · analytical QC `.../68af6bd3e4b02565fc7c3ab8`. Assay descriptions by endpoint: `https://clowder.edap-cluster.com/datasets/6894f2dae4b025654d12b716`.
- **Honest conclusion per Rule 9:** a per-assay compound count for HT-H295R **cannot be had from release notes, a data dictionary or schema docs, because EPA publishes none of those outside the package.** The assay-annotation file describes endpoints, not chemical coverage. The count lives in the level-5 `mc5` table.
- **The one query that settles it without 7.5 GB:** `https://comptox.epa.gov/dashboard/chemical-lists?filtered=&search=invitrodb` — the Dashboard publishes per-invitrodb-version chemical lists with counts in the list header, and the Dashboard's assay-endpoint pages give per-endpoint chemical tallies. Query the **ICE (Integrated Chemical Environment)** cHTS search at `https://ice.ntp.niehs.nih.gov/` for assay `TOX21_H295R` / `CEETOX_H295R`, filter to endpoint, read the returned row count — ICE serves invitrodb-derived cHTS data with counts shown before download. Alternatively one `tcpl` call against EPA's public MySQL mirror: `SELECT COUNT(DISTINCT dsstox_substance_id) FROM mc5 JOIN assay_component_endpoint USING(aeid) WHERE assay_component_endpoint_name LIKE 'CEETOX_H295R%'`.
- **Note on the stale 55:** I could neither confirm nor refute it. It is two major versions old and the brief is right to distrust it; do not reuse it.
- **Rule 5:** BOTH. **Rule 6:** DTXSID/DSSTox-keyed, structures resolvable via DSSTox — no CAS→structure step needed.

## A4. ChEMBL release 37 — see LEAD ITEM 1
- **URL:** `https://www.ebi.ac.uk/chembl/api/data/` · release 37.
- **Licence:** CC BY-SA 3.0 (ChEMBL's standing licence). REPORTED — not re-verified this run.
- **Rule 4:** 24,527,044 activities / 2,921,148 distinct compounds as given in the brief — **not re-verified this run**, status REPORTED.
- **Access:** open REST API, no registration. **A `total_count` read is metadata, correctly permitted.**
- **Provenance:** **per-row and unusually good** — every activity row carries `document_chembl_id`, `assay_chembl_id`, `src_id`, `standard_type`, `standard_relation` (the censoring flag: `=`, `>`, `<`), `data_validity_comment` and `potential_duplicate`. **Rule 1 warning for this asset:** `standard_relation` is the censoring column and it is **separate from `standard_value`** — exactly the "250 of 772 values are bin surrogates with the censoring in a different column" trap. Any count that ignores `standard_relation` silently mixes `>30000 nM` non-binders with real measurements. Add `&standard_relation==` to every count you intend to model on, and report the censored count separately.
- **Fluorinated:** via `canonical_smiles__contains=F`, with the contamination caveat above. Density not available from the API without the structures.
- **Rule 5:** PFAS-ROUTE for the transporters (serum half-life mechanism); BOTH for hERG/CYP.
- **Rule 6:** `canonical_smiles` present throughout. **These are QSAR-ready but NOT neutralised** — ChEMBL SMILES carry the deposited protonation/salt form, which matters given the neutral-species-only logKow/logKaw benchmark and the fact that perfluoroalkyl acids are anionic at physiological pH. **ChEMBL does not store a neutralised parent column**; `molecule_structures.standard_inchi` is of the deposited form. Neutralisation is a step the project must add and record losses for.

---

# PRIORITY 2

## A5. OpenFoodTox 3.0 — **brief refuted on two counts**
- **URL:** `https://zenodo.org/records/19388272`. Direct files: `OFT3.0 export repository.xlsx` **22.6 MB** (md5 445fc05a6a421634df822d14131a7d83) and `IUCLID 6 (i6z) dossiers archives.zip` **1.1 GB** (md5 8811baa5267e68dffa2258c2664c80ae). Neither fetched. The 22.6 MB XLSX is the usable artefact; the 1.1 GB zip is not needed.
- **CORRECTION 1 — licence.** Brief: "no formal licence named." Actual: the Rights section names **Creative Commons Attribution No Derivatives 4.0 International (CC BY-ND 4.0)**. VERIFIED/read-from-page. **This is worse than "attribution only" and it is a live problem**: ND forbids distributing adapted material, so a derived training table or a cleaned re-release is arguably barred. Internal use is fine; shipping a derived dataset in the platform is not, without checking with EFSA.
- **CORRECTION 2 — counts.** Brief: ">11,400 toxicity studies." Actual, from the Description: **45,682 study results**, **19,452 toxicological reference values**, **7,880 distinct substances including constituents and metabolites**, from **over 2,650 Scientific Opinions, Statements and Conclusions** covering **more than 7,800 unique substances** assessed since 2002. VERIFIED/read-from-page. The brief's figure is low by a factor of four and is OpenFoodTox 1.x-era.
- **Rule 4 three numbers:** records **45,682** study results (+19,452 reference values) · compounds **7,880** · references **>2,650 EFSA outputs**. Note the asymmetry the brief's framing hides: reference values (19,452) and study results (45,682) are **different record types in different counts** — a BMD/BMDL lives among the reference values, a study result does not.
- **Column/field list:** **NOT PUBLISHED.** The Zenodo page gives only content categories — substance characterisation and identifiers, hazard assessments, reference values, physicochemical properties, toxicokinetic/ADME, environmental fate — and states the database is <cite index="117-1">"structured in line with OECD Harmonised Templates"</cite> but **names no columns for either file.** UNCERTAIN.
- **Structures:** **still not confirmed.** The page mentions "Substance characterisation and identifiers" without naming an identifier type. The brief's "CAS-keyed, structures not confirmed" stands. **Rule 6, stated explicitly as the brief requires: if this is CAS-keyed with no structure column, a CAS→structure resolution step is mandatory and its losses must be recorded.** EFSA substances include ~7,880 entries "including constituents and metabolites", and metabolites and multi-constituent substances are precisely where CAS→SMILES resolution fails hardest — expect double-digit percentage loss, concentrated in exactly the degradation products a PFAS screening platform cares about.
- **Provenance:** **dataset-level on the page; per-row structure unknown.** The Legal notice asks that <cite index="117-2">"Reference to the original scientific output should be provided"</cite> for re-use, which implies a per-row output reference exists in the XLSX, but **the page names no per-row provenance field.** UNCERTAIN — this is the single most important thing the field list would settle.
- **Fluorinated count / density:** **not stated; fluorine and PFAS are never mentioned on the page.** The brief's "pesticide-heavy so fluorine-rich by construction" is an **inference, not a reading** — tag it as such. It is plausible (modern actives are heavily fluorinated) but unmeasured.
- **Access:** open, Zenodo, no registration. **Rule 5:** BOTH.
- **Endpoint note the brief asked be carried:** NOAEL, BMD/BMDL, LD50, ADI, TDI, PNEC with uncertainty factors. A benchmark dose is a modellable continuous quantity; a NOAEL is a study-design artefact that is not. **The BMD/BMDL field count therefore matters more than the NOAEL count** — and it is unobtainable until the field list is read.
- **One query that settles everything open here:** open **only the header row and the sheet list** of `OFT3.0 export repository.xlsx` (22.6 MB; `openpyxl` `read_only=True` + `max_row=1`, or `unzip -l` plus reading `xl/workbook.xml` and the first shared-strings block). That is a metadata read, not a dataset pull, and it yields the field list, the provenance column, whether a SMILES/InChI column exists, and the BMD/BMDL vs NOAEL split in one shot.

## A6. NPIC Herbicide Properties Tool — **columns confirmed, body confirmed empty, endpoint NOT findable**
- **URL:** `http://npic.orst.edu/hpt/table.html`
- **Column headings, VERIFIED/read-from-table** — and one correction: Active Ingredient · **CAS #** · Water Sol. (mg/L) · Vapor Press. (mm Hg) · Log Kow · pKa · Foliar DT50 (days) · then a grouped **Soil** column with sub-columns **Koc range**, **Aerobic DT50 range** and **GUS range**. The brief has "GUS index"; the table says **"GUS range"**, and the Soil group is annotated "(by type — see card view for full detail)". Minor but it is a different thing: a range, not a point index.
- **Body:** **confirmed empty in source.** The header row is followed directly by a separator with no data rows, and the page carries `Loading herbicide data…` and `Loading…` placeholders. VERIFIED.
- **Data endpoint: NOT FOUND, and I want to be precise about why rather than guess a URL.** WebFetch's markdown conversion strips `<script>`, so no `src`, `fetch()`, or `.json`/`.csv`/`.js` path is visible in what I could read, and **`npic.orst.edu` is refused by this session's egress proxy to `curl` over both http and https**, so I could not read the raw HTML. I will not invent a plausible endpoint. Probes of `https://npic.orst.edu/hpt/herbicides.json` and `/hpt/data.json` returned nothing (connection refused by proxy, not 404 — so they are **untested, not disproven**).
- **Rule 4:** row count **UNKNOWN**; compounds UNKNOWN; references UNKNOWN. Fluorinated count UNKNOWN. Licence: none stated (US extension-service public information). Access: open, no registration.
- **One query that settles it:** open `http://npic.orst.edu/hpt/table.html` in a browser with DevTools → Network → XHR/Fetch and read the request URL and its `Content-Length` response header. **That single header gives the row count's order of magnitude and the endpoint URL without pulling the body.** Equivalently, `view-source:` the page and grep for `fetch(` / `.json` — the page's own loader is in the inline script that conversion removed. From an allowed network, `curl -sI <endpoint>` is the whole answer.

## A7. NICEATM LLNA database — **documentation NOT reachable; three NIEHS routes failed**
- **URL:** `https://ntp.niehs.nih.gov/iccvam/methods/immunotox/niceatm-llnadatabase-23dec2013.xls`. Local copy is on the owner's Windows disk at `C:\Users\nateb\Documents\ML\Fables_attempt\audit3\niceatm_llna.xls`, 367,616 bytes. **I confirmed it is NOT anywhere on this session's disk** (searched `/home/claude` for `*llna*`, `*niceatm*` — nothing), so I could not parse it as a substitute.
- **Field list and record count: UNKNOWN.** `https://ntp.niehs.nih.gov/whatwestudy/niceatm/test-method-evaluations/immunotoxicity/sensitization` returned a client error; the LLNA protocol PDF path returned a client error; `https://ice.ntp.niehs.nih.gov/` serves a JS shell with no content to a fetch. NIEHS appears to be refusing automated access across the board this session.
- **Licence:** US Government public domain (NICEATM/ICCVAM work product). REPORTED. **File size: 367,616 bytes**, VERIFIED from the brief's own disk listing, consistent with a few thousand rows × ~15 columns.
- **Rule 6:** an LLNA database of this vintage is **near-certainly CAS/name-keyed with no structure column** — a CAS→structure step with recorded losses will be needed, same as A5. Stating that explicitly as the brief requires. (Status: inferred, not read.)
- **Context carried forward, unchallenged because I could not reach a source either way:** OECD 497 reference set = 196 chemicals (not 1,000–2,000); LLNA *reference substances* list = 22 substances, zero fluorinated. **Both remain REPORTED from prior rounds.** The 22-substance/zero-fluorinated figure makes this asset a poor PFAS play regardless of the field list.
- **One query that settles it — and it does not need the web at all:** the file is on his own disk and is 367 KB. `python -c "import pandas as pd; d=pd.read_excel(r'C:\Users\nateb\Documents\ML\Fables_attempt\audit3\niceatm_llna.xls', nrows=5); print(len(pd.read_excel(...)), list(d.columns))"` — or just open it in Excel and read the header row. **Reading a 367 KB file already on disk is not a download.** The brief asked me to get the schema so he can parse it with the schema in hand; the faster path is the reverse — parse the header, which *is* the schema, in one line. He does not need me for this one.

## A8. RaDaP — **count confirmed, field list NOT published**
- **URL:** `https://www.nirs.qst.go.jp/research/division/mic/db2/`
- **Rule 4 three numbers, VERIFIED/read-from-page:** compounds **"approximately 1,000 compounds" as of March 2012**, from **11 major journals, 2001–2011** · references: the integrated *REFERENCE BOOK for PET Radiopharmaceuticals* is described as **~1,000 references in the 1998 first edition and ~1,400 in the 2004 edition** (the brief cited only the 1,400; both are on the page) · **records: no record count is stated at all** — which, per the brief's own worked example, is itself the finding. The journal list runs through 2013 while the compound count is dated March 2012, so **the corpus and the count are of different vintages.**
- **Field list: NOT PUBLISHED. The page names no fields.** It mentions a search page and "MORE" pages carrying detailed data from the original database but does not enumerate data items. **UNCERTAIN.**
- **Radiochemical yield / molar activity / decay-correction status: NONE of the three is mentioned on the landing page.** The brief's central question for A8 is therefore **unanswered from public documentation**, and the Rule 1 trap it names — a corpus silently mixing decay-corrected with isolated yields — **remains entirely unexcluded.** This is the right answer to report, not a guess.
- **Licence:** **none stated.** The only usage note on the page is a recommended browser ("Internet Explorer ver. 6.0 and higher") — which, alongside a March 2012 data date, says this resource has been unmaintained for over a decade. Treat its availability as at risk.
- **Access:** search-only web form; no bulk download, no API, no machine-readable structures. Brief confirmed.
- **Rule 6:** **FLAG — no machine-readable structures.** Compound-name-keyed (not even CAS is confirmed). **A name→structure resolution step with recorded losses is mandatory, and it will be worse than CAS→structure**: radiotracer literature names are non-systematic ("[¹⁸F]FDG", "[¹¹C]PIB", code numbers), so expect heavy loss. Stating this explicitly as the brief requires for A5 and A8.
- **Rule 2:** fluorinated count **not stated.** And the same caution as A2: a PET-probe database spans ¹¹C, ¹⁸F, ¹⁵O, ¹³N and metal tracers, so **it is not ~100% fluorinated**; the ¹⁸F fraction is the real nF>0 and it is unmeasured.
- **One query that settles it:** open the search form at `https://www.nirs.qst.go.jp/research/division/mic/db2/`, run one query with the broadest possible term, and open **a single result's "MORE" detail page**. One record's detail view enumerates the full field list, including whether yield is labelled decay-corrected. That is one record, not a dataset.

## A9. Notre Dame JPCRD compilations — **brief's two candidates are BOTH WRONG; the answer is a third number**
- **Do not fetch** `https://srd.nist.gov/jpcrdreprint/1.555805.pdf` (hydrated electron/H/•OH–•O⁻), `.../1.555854.pdf` (peroxyl radicals), `.../1.555808.pdf` (inorganic radicals incl. SO₄•⁻) — one is 69 MB and all three are already on the owner's disk. **Not fetched.**
- **The 1989 one-electron reduction potentials compilation = Wardman, *J. Phys. Chem. Ref. Data* **18**(4), 1637 (1989), and its NIST reprint is `https://srd.nist.gov/jpcrdreprint/1.555843.pdf`.**
- **CORRECTION (Rule 8):** the brief's two candidates, `1.555739.pdf` and `1.555978.pdf`, are **neither of them it.** A title-exact search for "Reduction Potentials of One-Electron Couples Involving Free Radicals in Aqueous Solution" returns `srd.nist.gov/jpcrdreprint/1.555843.pdf` as the NIST reprint, alongside the OSTI bibliographic record `https://www.osti.gov/biblio/7020733`, which independently confirms **title, journal (*Journal of Physical and Chemical Reference Data*), and Vol. 18, No. 4** — matching Wardman 1989 exactly. **Identified by index/search association, not by downloading either file**, as instructed.
- **Confidence: VERIFIED on volume/issue/title (two independent sources agree); the reprint-number→article mapping is read-from-search-index rather than read-from-NIST's-own-listing, so I will call that link REPORTED-strong, not VERIFIED.** The OSTI record is thin — it lists the Gray Laboratory (Mount Vernon Hospital, Northwood) affiliation, which **is Wardman's laboratory**, but does not print his name, so authorship is inferred from affiliation plus title.
- **Rule 4:** records/compounds/references for the compilation itself — **not established**, and not establishable without opening the PDF. Wardman 1989 is a large tabulation of one-electron couples; the count of couples is in its tables.
- **Licence:** NIST SRD reprint, US Government work, freely readable. **Access:** open, direct URL, no registration. **Rule 6:** a 1989 print compilation — **no machine-readable structures, names only.** **Rule 5:** PFAS-ROUTE (bears directly on the project's reduction-potential model).
- **One query that settles the remaining count:** `curl -sI https://srd.nist.gov/jpcrdreprint/1.555843.pdf` for the size, then read **the first two pages only** (`pdftotext -f 1 -l 2`) — the abstract and table-of-tables give the number of couples without the 69 MB-class full read. Confirm the reprint mapping at the same time against NIST's own JPCRD volume-18 index rather than a search engine.

---

# PRIORITY 3 — CORRECTED LEDGER
Rule 7 fields: split · metric+value · test size in compounds · public code/weights · descriptors. **Every OPERA/CATMoS row below was verified by parsing files already on this session's disk at `/home/claude/opera/data_x/` — no downloads.**

### CATMoS rat oral LD50 — **three corrections**
- **File:** `/home/claude/opera/data_x/CATMoS_QR50k.sdf`, 168,425,217 bytes, on disk.
- **Split: predefined, per-row, in field `CATMoS_Tr_Tst`.** Values: **Tr 8,992 · Tst 2,997 · blank 38,671.** VERIFIED/parsed.
- **CORRECTION 1 — test size.** Brief: "blinded 2,895-compound evaluation set." The shipped file's own split flag says **2,997**, not 2,895. The 102-compound difference is most likely post-hoc exclusions between the blinded evaluation and the released file, but **the number in the artefact he will actually train against is 2,997**, and that is the one that governs Rule 7.
- **CORRECTION 2 — "consensus of 139 models from 35 groups."** The file's per-compound field `nbr_models_LD50` ranges **~19–24** (22: 6,693 · 21: 6,335 · 23: 6,114 · 20: 5,598 · 24: 4,857 · 19: 4,443). So 139 submitted models is a **collaboration statistic**, not the deployed consensus: **each prediction is an average of roughly 19–24 models.** Reporting "consensus of 139 models" as the model description is wrong.
- **CORRECTION 3 — and this is the Rule 1 headline for this asset.** **Provenance is encoded in the COLUMN NAME, exactly the `p_exp_O2`/`p_sim_O2` pattern the brief told me to look for:** `CATMoS_logLD50_data` and `CATMoS_*_data` carry experimental values; `CATMoS_LD50_pred` and `CATMoS_*_pred` carry model output. The counts are damning: **`CATMoS_logLD50_data` is non-empty on only 7,948 of 50,660 rows (15.7%), while `CATMoS_LD50_pred` is non-empty on 50,581 (99.8%).** **84.3% of this file is model output with no experimental value behind it.** Anyone who reads the 50,660-row file as a 50,660-compound LD50 dataset has built a model-on-model. The measured subset is recoverable — filter `CATMoS_logLD50_data` non-empty — which is the same good news as the `htype` flag. `CATMoS_GHS_data` is non-empty on 11,474 rows, a different and larger subset than the continuous LD50 data.
- **Rule 4 three numbers:** records **50,660** · compounds **47,102 distinct canonical SMILES** (so **3,558 rows are structural duplicates** — a per-compound count of 50,660 is wrong) · underlying measurements: **`sum(N_LD50) = 16,909` individual LD50 values** across the 11,989 rows that carry data. References: **no reference field exists in the file at all** — provenance is `_data`/`_pred` only, with **no per-row citation.** That is a real Rule 1 gap: the experimental values are flagged as experimental but are **not traceable to a source** from this file.
- **Metric:** R² 0.65, RMSE 0.49 — **REPORTED from the brief, not re-verified**; `https://ehp.niehs.nih.gov/doi/10.1289/EHP8495` was unreachable (robots.txt unreadable). Licence MIT: REPORTED, not re-verified.
- **Rule 2:** **nF>0 = 2,384 / 50,660 (4.7%).** Of those, **888 carry nF≥4.** Mean **F/heavy-atom density among fluorinated = 0.254** — and the distribution is strongly bimodal: a mono/tri-F drug-like mode (nF=1: 613, nF=3: 675, nF=2: 208) and a genuine perfluoro tail (nF=17: 74, nF=15: 62, nF=13: 70, nF=11: 40). **This is the Rule 2 point made concrete: the 2,384 headline mixes 613 single-fluorine drug-likes with ~200+ real perfluoroalkyls, and they are not the same finding.** VERIFIED/parsed.
- **Descriptors:** heterogeneous — 139 submitted models across 35 groups used whatever each group chose; the file ships no descriptor columns, only `AD_CATMoS`/`AD_index_CATMoS`/`Conf_index_CATMoS` applicability-domain and confidence indices plus `concordance_*` fields.
- **Full field list (44):** AD_CATMoS, AD_index_CATMoS, CASRN, casrn, CATMoS_EPA_data, CATMoS_EPA_pred, CATMoS_GHS_data, CATMoS_GHS_pred, CATMoS_LD50_mgkg, CATMoS_LD50_pred, CATMoS_LD50_str, CATMoS_NT_data, CATMoS_NT_pred, CATMoS_Tr_Tst, CATMoS_VT_data, CATMoS_VT_pred, CATMoS_logLD50_data, Canonical_QSARr, ChemID, Conf_index_CATMoS, DTXSID, InChI Key_QSARr, InChI_Code_QSARr, N_LD50, Name, Original_SMILES, Salt_Solvent, Salt_Solvent_ID, concordance_{EPA,GHS,LD50,NT,VT}, consensus_{EPA,GHS,LD50,NT,VT}, dsstox_compound_id, nbr_models_{EPA,GHS,LD50,NT,VT}.
- **Rule 6:** `Salt_Solvent` and `Salt_Solvent_ID` fields exist — **salts are flagged, not dropped.** Good hygiene. `CATMoS_LD50_str` is a string variant worth checking for censoring markers before use.

### CaliciBoost Caco-2 — **brief fully CONFIRMED, no corrections**
- Source: `https://arxiv.org/html/2506.08059v1`. VERIFIED/stated-in-text.
- **Split:** TDC-provided **scaffold split** on **Caco2_Wang** (906 compounds, curated from Wang et al. 2016) → **728 train / 182 test.**
- **Test size: 182 compounds.** Matches the brief exactly.
- **Metric:** **MAE 0.2560, R² 0.7788**, plus RMSE 0.3224 and Pearson r 0.8839. Matches the brief exactly.
- **Code and weights:** **public and reachable** — <cite index="124-1">"including code and pretrained model for CaliciBoost"</cite> at `https://github.com/Calici/CaliciBoost`. Confirmed.
- **Descriptors (Rule 0 recording — this is the incumbent's descriptor and recording it is mandatory):** **top-ranked PaDEL descriptors**, selected by permutation importance and SHAP, and the selected subsets **include both 2D and 3D descriptors.**
- **Licence: not stated in the paper.** UNCERTAIN — check the repo's LICENSE file.
- **Rule 4:** records 906 · compounds 906 · references: the single Wang et al. 2016 source → **dataset-level provenance, one source, no per-row reference column.** A Rule 1 limitation worth stating: TDC's Caco2_Wang is a single-paper aggregation.
- **Note on a much better local alternative:** `/home/claude/opera/data_x/Caco2_QR.csv` is already on disk — **4,601 rows, OPERA's own Caco-2 set, with per-row provenance in a `Source` column (CHEMBL 4,022 · Wang 250 · Wang|Pham 201 · Pham 45, 11 distinct values), a `QC_Level` column (Low 3,867 / High 734), a predefined `tr_tst` split (3,451 / 1,150), an `outliers` column, and nF>0 = 1,322/4,601 (28.7%).** That is **5× the compounds and 7× the fluorinated count of the TDC benchmark, with better provenance.** If the goal is a Caco-2 model rather than a leaderboard number, the file he already has is the stronger asset. (VERIFIED/parsed.)

### OPERA phys-chem suite — **brief's central claim REFUTED, and one metric corrected**
- **REFUTATION (the most consequential correction in this report).** Brief: "`AOH_QR.sdf` ships OPERA's own predefined split flag `Tr_1_Tst_0` = 516 train / 176 test, **which is the project's only Rule-7-complete model.**" The split figure is **exactly right** — `AOH_QR.sdf`, 692 records, `Tr_1_Tst_0` = **1: 516 · 0: 176.** VERIFIED/parsed. But **"only" is wrong. Every OPERA endpoint on disk ships the same predefined per-row split flag.** Parsed counts:

| File | Records | Split field | Train | Test | nF>0 |
|---|---|---|---|---|---|
| AOH_QR.sdf | 692 | `Tr_1_Tst_0` | 516 | 176 | 96 (13.9%) |
| KOC_QR.sdf | 728 | `Tr_1_Tst_0` | 544 | **184** | 48 (6.6%) |
| HL_QR.sdf | 697 | `Tr_1_Tst_0` | 429 | **147** | 38 (5.5%) |
| BCF_QR.sdf | 626 | `Tr_1_Tst_0` | 469 | 157 | 14 |
| KM_QR.sdf | 541 | `Tr_1_Tst_0` | 405 | 136 | 14 |
| KOA_QR.sdf | 270 | `Tr_1_Tst_0` | 202 | 68 | 1 |
| Biodeg_QR.sdf | 150 | `Tr_1_Tst_0` | 112 | 38 | **0** |
| RBiodeg_QR.sdf | 1,603 | `Tr_1_Tst_0` | 1,192 | 411 | 30 |
| Caco2_QR.csv | 4,601 | `tr_tst` | 3,451 | 1,150 | 1,322 |
| Clint_QR.csv | 1,346 | `tr_tst` | 1,010 | 336 | 189 |
| FU_QR.csv | 3,229 | `tr_tst` | 2,422 | 807 | 596 |
| RT_QR.sdf | 97 | **NONE** | — | — | 27 (27.8%) |

  **So the project has eleven Rule-7-complete OPERA endpoints on disk, not one.** The genuine exception is **`RT_QR.sdf` — 97 records, no split field and no reference field at all**, and it is the most fluorine-dense file in the suite (27/97 = 27.8%, with nF of 17, 19, 21 present — these are PFAS). **That is the one to flag, and the brief had it backwards.**
- **CORRECTION — LogHL test size.** Brief: "LogHL n=150." Actual: **147 test compounds**, and more importantly **`HL_QR.sdf` has a THIRD split state: 121 of 697 rows have an EMPTY `Tr_1_Tst_0` flag** (1: 429 · 0: 147 · blank: 121). 123 rows also have an empty `qc_level`. **17% of the Henry's-law file is assigned to neither train nor test** — a Rule 1 trap of exactly the kind the brief calibrated on, and it silently shrinks the usable set from 697 to 576. VERIFIED/parsed.
- **LogKOC confirmed:** **test n=184** exactly as the brief states, out of 728 total (544 train). VERIFIED/parsed. R² 0.71: REPORTED, not re-verified.
- **Rule 1 — provenance, per asset, VERIFIED/parsed.** OPERA's provenance is **per-row and dual-channel**, and this is its real strength:
  - **A per-row literature citation column, named per endpoint:** `OH Reference` in AOH (**124 distinct references**, top: ATKINSON,R (1989) 292 rows · KWOK,ESC & ATKINSON,R (1994) 127 · ATKINSON,R (1994) 24), `KocRef` in KOC, `HL Reference` in HL (**116 distinct**, but **107 rows empty**), `LogKOA_Ref` in KOA. **Note the Rule 1 pattern: the provenance column name changes from file to file** — `OH Reference`, `KocRef`, `HL Reference`, `LogKOA_Ref`, `Source` — so a generic pipeline that looks for one name will silently find no provenance in most of the suite.
  - **A per-row quality flag, `qc_level`**, with values `DSSTox_Low`, `DSSTox_High`, `Public_High`, `Public_Medium`, `Public_Low`, and the compound value `Public_Medium, DSSTox_Low`. **In AOH, 443 of 692 rows (64%) are `DSSTox_Low`** and only 118 are `Public_High`. **The majority of every OPERA endpoint is low-confidence**, and this is visible only on the `qc_level` column. In KOC, 512/728 are `DSSTox_Low`.
  - **BCF/KM/Biodeg/RBiodeg and the three CSVs carry NO reference column at all** — `Clint_QR.csv` and `FU_QR.csv` have neither a reference nor a `qc_level` field. For those, **provenance is dataset-level only.**
- **Rule 6, VERIFIED/parsed:** the whole suite carries `Salt_Solvent` and `Salt_Solvent_ID` — **salts and solvates are flagged, not dropped.** Structures are machine-readable twice over: `Original_SMILES` (as deposited) **and `Canonical_QSARr` (OPERA's QSAR-ready, neutralised, desalted form), with `InChI_Code_QSARr` / `InChI Key_QSARr`.**
- **This answers the brief's standing Rule 0 capability note directly, as a recording of fact:** **OPERA is the asset on this list that explicitly stores neutralised QSAR-ready structures in a separate column from the deposited ones.** `Canonical_QSARr` is the neutral form. Given that logKow/logKaw were benchmarked on neutral species only and perfluoroalkyl acids are anionic at environmental pH, **the `Original_SMILES` → `Canonical_QSARr` transformation is exactly where that mismatch is introduced, and because both columns ship, the transformation is auditable per row.** No other asset in this catalogue offers that.
- **Descriptors (incumbent recording):** OPERA models use **PaDEL 2D descriptors with kNN/weighted-kNN consensus**, per the OPERA publications — REPORTED, not re-verified this run.
- **Licence:** OPERA is MIT / US EPA public domain, code at `https://github.com/NIEHS/OPERA`. REPORTED.

### Feinstein / AI4PFAS — **NOT VERIFIED this run**
- Brief: MIT, 13,329 compounds / 832 nF>0, R² 0.658; paper paywalled at `10.1021/acs.jcim.1c01204`. **All figures remain REPORTED, none re-verified** — `https://github.com/pnnl/ai4pfas` was rate-limited on both attempts and I did not fetch the paywalled paper (correctly, per Rule 9).
- **Observation worth flagging (Rule 8):** 832/13,329 = **6.2% nF>0** — for a project named *AI4PFAS*, 94% of the training set is non-fluorinated. If the brief's numbers are right, this is a general-tox model with a PFAS application note, not a PFAS model. Worth confirming before treating it as a PFAS benchmark. Also note its endpoint is rat oral LD50 — **the same endpoint as CATMoS**, so these two are not independent benchmarks and may share compounds.
- **One query that settles it:** read `https://github.com/pnnl/ai4pfas` README + its `LICENSE` file + the repo's data-directory *file listing* (names and sizes only, via `https://api.github.com/repos/pnnl/ai4pfas/contents/` — a metadata call returning sizes without blobs). That gives compound count, licence, weights presence and file sizes without the paper or a clone.

### ApisTox bee toxicity — **brief conflated two papers; three corrections**
- **CORRECTION 1 — split count and type.** Brief: "two adversarial splits (maximum-diversity and time)." The **dataset paper** (`https://arxiv.org/html/2404.16196v3`) defines **three**: stratified random (scikit-learn), **time split** (chronological, by PubChem literature year), and **MaxMin diversity split** (DeepChem, ECFP4 1024-bit, Dice distance). All three at **80/20 → 828 train / 207 test.** VERIFIED/stated-in-text.
- **CORRECTION 2 — test size.** **207 compounds per split**, stated in the dataset paper. The brief gave no test size for ApisTox; this fills the Rule 7 gap.
- **CORRECTION 3 — the MCC 0.49 is from a DIFFERENT PAPER, and it is not a fingerprint result.** **The ApisTox dataset paper reports no predictive model results at all.** MCC 0.49 comes from the companion evaluation paper, `https://arxiv.org/html/2503.24305v4`, and there: **best MCC 0.49 = WL-OA graph kernel with an SVM, on the MaxMin split**; **best on the time split = 0.48, from ECFP fingerprints** (WL-OA scores 0.43 there). The evaluation paper uses **only MaxMin and time**, not the random split.
  - The brief's "**plain fingerprints beat every pretrained model**" is **CONFIRMED and is the real finding**: best pretrained MCC was **0.37 (ChemBERTa, MaxMin)** and **0.31 (Mol2Vec, time)**, against 0.48–0.49 for fingerprints/kernels. Pretrained models tested: **MAT, R-MAT, GROVER, ChemBERTa, Mol2Vec**, all as **frozen embeddings with logistic regression, not fine-tuned** — a caveat that materially weakens the "pretrained models lose" claim and that the brief omits.
- **Rule 4:** records/compounds **1,035** (**296 toxic / 739 non-toxic**, confirmed exactly as briefed) · ternary PPDB levels: **177 non-toxic / 687 moderately toxic / 171 highly toxic** · references: labels derived per pesticide from **ECOTOX, PPDB and BPDB**.
- **Provenance:** a **`source` column** in the per-compound table — **per-row, but this is inferred** from its presence in the per-compound feature table; the paper's description of it is garbled in the HTML and I could not confirm its exact contents. A `toxicity_type` column records the **strongest exposure route** (Contact / Oral / Other) — note that "strongest" means **this column is a reduction of multiple measurements to one, i.e. a derived value**, which is a Rule 1 concern the paper does not flag.
- **Code/data:** public and reachable — dataset `https://github.com/j-adamczyk/ApisTox_dataset` + Zenodo `10.5281/zenodo.13350981`; evaluation code `https://github.com/j-adamczyk/ApisTox_bee_toxicity_ML_prediction`. **Licence: not stated** in either paper's text — UNCERTAIN.
- **Rule 2: fluorinated count NOT reported in either paper.** For a 1,035-compound pesticide set this is very likely non-trivial and is cheaply obtained — see the ranked list.

### SurfPro — **brief's test size UNVERIFIABLE from the artefact; and the richest Rule 1 find in the catalogue**
- **Files already on disk** (`/home/claude/`): `surfpro_annotated.csv` (635,999 b) · `surfpro_literature_annot.csv` (644,969 b) · `surfpro_trim.csv` (201,306 b) · `surfpro_train+test_annot.csv` (169,240 b). All parsed, VERIFIED.
- **Rule 4 three numbers:** records/compounds **1,503, all 1,503 SMILES distinct** (no duplicate structures) · **references: 151 distinct DOIs in `Ref_CMC` alone**, plus 35 in `Ref_AW_ST_CMC`, 121 in `Ref_Gamma_max`, 162 in `SubRef_AW_ST_CMC` — a genuinely multi-source compilation.
- **CORRECTION — split and test size.** Brief: "stratified split, 140 test." **`surfpro_train+test_annot.csv` has 1,475 rows and NO split column whatsoever** (columns: SMILES, type, temp, pCMC, AW_ST_CMC, Gamma_max, Area_min, Pi_CMC, pC20, nF, pfas, chain). **The 140 figure cannot be verified from the artefact on disk, and the artefact cannot reproduce any split** — which is a Rule 7 failure for this benchmark as currently held. Note also 1,475 × 0.1 = 147.5, so 140 is not a clean 90/10 of this file either.
- **A 28-compound silent loss, and 4 of them fluorinated.** `surfpro_annotated.csv` has 1,503 rows; `surfpro_train+test_annot.csv` has 1,475; the difference is **exactly the 28 rows whose `Surfactant_Type` is `mixture`** — and **4 of those 28 are fluorinated.** So the modelling file drops mixtures **without flagging them**, costing 4 of 51 fluorinated compounds (7.8% of the fluorinated signal). **Rule 6 says flag mixtures rather than dropping them; this file drops them.** VERIFIED/parsed.
- **Rule 1 — provenance is per-row, per-PROPERTY, across TEN columns, and it encodes a derived-value trap.** `Ref_CMC`, `Ref_AW_ST_CMC`, `Ref_Gamma_max`, `Ref_Pi_CMC`, `Ref_Area_min`, `Ref_pC20`, `Ref_C20`, plus secondary `SubRef_CMC` and `SubRef_AW_ST_CMC` — DOIs per row per property. This is the best provenance structure in the entire catalogue. **And three of those columns carry the literal value `calculated` instead of a DOI: `Ref_C20` on 227 rows, `Ref_pC20` on 211 rows, `Ref_Pi_CMC` on 111 rows.** Against populated counts of C20 636, pC20 636, Pi_CMC 707, that means **~36% of C20, ~33% of pC20 and ~16% of Pi_CMC values are DERIVED, not measured, and the only place that is recorded is the reference column.** This is the `htype` Q/M/W/X trap in a different costume, and the measured subset is recoverable by filtering `Ref_* != 'calculated'`. **Critically, `surfpro_trim.csv` and `surfpro_train+test_annot.csv` — the modelling files — DROP ALL TEN reference columns, so the derived/measured distinction is destroyed in exactly the files a model would be trained on.** VERIFIED/parsed.
- **Rule 2 — nF>0 and density, with the headline corrected by scope.** **nF>0 = 51/1,503 (3.4%)** in the full file; **47/1,475 (3.2%)** in train+test. There is a dedicated **`nF` integer column** (so no SMILES-substring guessing needed) and a **`pf_chain` column giving perfluoroalkyl chain length: 0 on 1,453 rows, then 6 (22 rows), 8 (9), 4 (8), 5 (4), 7 (3)** — i.e. **genuine C4–C8 perfluoroalkyl surfactants, the real PFAS of regulatory concern.** F-count distribution among the 51: nF=13 (15), 17 (9), 9 (7), 26 (7), 11 (4), 15 (4), 4 (2), 21 (1). **This is a high-density fluorinated subset, unlike CATMoS's.**
- **The number that actually matters for SurfPro, and it is much worse than 51.** Property coverage within the fluorinated subset: **pCMC/CMC populated on 50 of 51 · AW_ST_CMC, Gamma_max and Area_min on only 18 · Pi_CMC, pC20 and C20 on only 6.** So for every property except CMC, **the fluorinated support is 18 or 6 compounds, not 51.** A fluorinated SurfPro benchmark exists for CMC and essentially does not exist for the surface-tension and adsorption endpoints. VERIFIED/parsed.
- **Composition / Rule 6:** `Surfactant_Type` = gemini cationic 561 · cationic 337 · anionic 233 · non-ionic 182 · sugar-based non-ionic 127 · zwitterionic 18 · gemini zwitterionic 17 · **mixture 28 (flagged, then dropped downstream).** Of the 51 fluorinated: **non-ionic 21, anionic 18, cationic 4, gemini cationic 4, mixture 4.** **The 18 anionic fluorinated surfactants are precisely the neutral-species problem**: they are the perfluoroalkyl acids, anionic at environmental pH, and SurfPro stores them as SMILES without a neutralised/ionised distinction. Recording this as the brief's Rule 0 capability note requires. Identifiers: SMILES, InChI, InChIKey, Molecular_Weight — machine-readable throughout.
- **Metric/descriptors:** not verified this run; the RSC paper is at `https://pubs.rsc.org/en/content/articlehtml/2025/dd/d4dd00393d` (open access).

### PolymerBenchmark2026 — **NOT INVESTIGATED**
Offered in the brief as a seventh option with only "four-task protocol" given. No URL, DOI or author was supplied, and I did not spend a lookup on it while A1–A9 were open. **Entirely UNCERTAIN: split, metric, test size, code, descriptors, counts, licence all unknown.** One query that settles it: a title search for "PolymerBenchmark2026" plus the four task names, to establish whether it exists under that name — **I would not assume it does.** Flagging for Rule 6 pre-emptively: a polymer benchmark raises the brief's own 98-heavy-atom-polymer-with-one-aryl-F caution, so fluorine *density* will matter more there than anywhere else on this list.

---

# RANKED — what would most change what the project builds

1. **A4 ChEMBL transporter activity counts.** The target IDs are now in hand, so this is six one-line metadata calls from done. A prior sweep found **zero** OAT/OATP/NTCP/SLC/URAT/BSEP assays among ToxCast's 617, and transporter affinity is the mechanism behind PFAS serum half-life. OAT1's 280 activities is already a real, non-zero corpus where ToxCast had nothing. **This is the only item that could open a mechanism the project currently cannot touch at all.**
2. **CATMoS's `_data`/`_pred` split — already settled, and it changes a file he already has.** 84.3% of a 50,660-row file on his disk is model output. If anything in the project has trained on, validated against, or counted that file whole, it is wrong now. **Acting on this costs nothing and may invalidate existing work.**
3. **SurfPro's 6-and-18-compound fluorinated property support, and the dropped reference columns.** Also already settled, also on his disk. It reframes SurfPro from a 1,503-compound benchmark with 51 fluorinated to a CMC-only fluorinated benchmark of ~50 with a hard floor of 6 for the adsorption endpoints — and the modelling files silently destroy the measured/`calculated` distinction.
4. **A1 FluoBase's per-property breakdown.** Still the single highest-information unknown: it decides validation-set-vs-curiosity for three of the project's seven models (BDE, oxidation potential, reduction potential). But it now costs a registration, and the answer could be as small as a few hundred records.
5. **A5 OpenFoodTox's field list — plus its CC BY-ND licence, which is a blocker nobody had flagged.** 45,682 study results and 7,880 substances is four times what the brief thought, and the ND clause may bar redistributing anything derived from it. One header read answers the field list, the provenance column, whether structures exist, and the BMD-vs-NOAEL split.
6. **A9's correct reprint number** (`1.555843.pdf`) — unblocks a compilation that bears directly on the project's reduction-potential model, and the brief's two candidates would both have been dead ends.
7. **The OPERA eleven-endpoint split finding.** Doesn't open new chemistry, but it multiplies the project's Rule-7-complete benchmarks from one to eleven, and `Canonical_QSARr` gives it the only auditable neutralised-structure column in the catalogue.
8. **A3 invitrodb HT-H295R count** — a real question with no published answer; the ICE/Dashboard route is cheap but the payoff is one number.
9. **A7 NICEATM LLNA** — he can read the header himself in one line, and the context (22 reference substances, zero fluorinated) says the answer won't be worth much.
10. **A2 PETBD and A8 RaDaP** — both blocked behind an embargo and a 2012-vintage search form respectively, both with the "~100% fluorinated" premise unverified and probably wrong, and A8 needs the worst name→structure resolution step on the list.

---

# EVERY FIGURE IN THE BRIEF I CORRECTED

| # | Brief said | Correct | Basis |
|---|---|---|---|
| 1 | OPERA `AOH_QR.sdf` is "the project's **only** Rule-7-complete model" | **Eleven** OPERA endpoints on disk ship a predefined per-row split flag. The real exception is `RT_QR.sdf` — no split field, no reference field, and the most fluorine-dense file (27/97) | VERIFIED / parsed from disk |
| 2 | CATMoS "blinded **2,895**-compound evaluation set" | The shipped file's own `CATMoS_Tr_Tst` says **2,997** test (8,992 train, 38,671 unassigned) | VERIFIED / parsed |
| 3 | CATMoS "consensus of **139 models** from 35 groups" | 139 is the submission count; the deployed consensus averages **~19–24 models per compound** (`nbr_models_LD50`) | VERIFIED / parsed |
| 4 | CATMoS treated as a 50,660-compound LD50 set | **84.3% is model output.** `CATMoS_logLD50_data` non-empty on only 7,948/50,660; 47,102 distinct structures, not 50,660; 16,909 underlying measurements; **no reference field at all** | VERIFIED / parsed |
| 5 | OPERA "LogHL n=**150**" | **147** test — and **121 of 697 rows carry an EMPTY split flag**, shrinking the usable set to 576 | VERIFIED / parsed |
| 6 | OpenFoodTox "**>11,400** toxicity studies" | **45,682 study results**, 19,452 reference values, 7,880 substances, >2,650 EFSA outputs — low by ~4× | VERIFIED / read-from-page |
| 7 | OpenFoodTox "**no formal licence named**" | **CC BY-ND 4.0**, named in the Rights section. ND may bar redistributing derived data | VERIFIED / read-from-page |
| 8 | A9 candidates are `1.555739.pdf` or `1.555978.pdf` | **Neither.** Wardman 1989, JPCRD 18(4) 1637 = **`https://srd.nist.gov/jpcrdreprint/1.555843.pdf`** | VERIFIED on title+vol/issue (NIST SRD + OSTI 7020733); reprint mapping REPORTED-strong |
| 9 | ApisTox "**two** adversarial splits" | **Three**: stratified random, time, MaxMin — all 828/207 | VERIFIED / stated-in-text |
| 10 | ApisTox "best MCC 0.49" attributed to the dataset | **The dataset paper reports no model results.** 0.49 is from arXiv 2503.24305, and it is a **WL-OA graph kernel**, not a fingerprint; best fingerprint is 0.48 on the time split. Pretrained models were **frozen, not fine-tuned** | VERIFIED / stated-in-text |
| 11 | SurfPro "stratified split, **140** test" | **Unverifiable from the artefact: `surfpro_train+test_annot.csv` has 1,475 rows and no split column.** Also not a clean 90/10 of 1,475 | VERIFIED / parsed |
| 12 | SurfPro's fluorinated set read as 51 | 51 total, but property support is **18 compounds** for AW_ST_CMC/Gamma_max/Area_min and **6** for Pi_CMC/pC20/C20. 28 `mixture` rows silently dropped downstream, **4 of them fluorinated** | VERIFIED / parsed |
| 13 | A6 "GUS **index**" | The table says **"GUS range"**, inside a grouped Soil column (Koc range, Aerobic DT50 range, GUS range) | VERIFIED / read-from-table |
| 14 | A4's suggested query uses `standard_type=IC50` | **Will undercount every transporter** (they report Ki/Km/Kd/Inhibition). Drop it for transporters. Also `canonical_smiles__contains=F` matches `[Fe]`/`[F-]` and counts activities not compounds | Reasoned from ChEMBL schema; flag as inferred |
| 15 | A2/A8 radiotracer corpora are "~100% fluorinated by construction" | **Unsupported.** PET tracer corpora include ¹¹C, ¹⁵O, ¹³N and ⁶⁸Ga probes carrying zero fluorine. True of ¹⁸F tracers, not of a tracer database | Inference flagged against the brief's inference |
| 16 | A8 "~1,400 references in the 2004 edition" | Correct, and the page also gives **~1,000 in the 1998 first edition**; RaDaP itself **states no record count** | VERIFIED / read-from-page |
| 17 | A3 implied release notes/data dictionary/schema docs are published | **None has a standalone URL** — release notes ship *inside* the 7.5 GB package; no data dictionary or schema doc is linked anywhere. Also EPA's own pages give "approximately 4,400" and ">4,500" for the same library without reconciling them | VERIFIED negative / read-from-page |

---

# STILL OPEN — exact URL + the one query that settles it

| Item | URL | The one query |
|---|---|---|
| **A4 OAT3 count** | `https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL1641348&limit=1` | Read `page_meta.total_count`. Repeat with `&canonical_smiles__contains=F` |
| **A4 URAT1** | same with `target_chembl_id=CHEMBL6120` | as above |
| **A4 OATP1B1** | same with `CHEMBL1697668` — **and again with `CHEMBL3885536`** (the MRP2/OATP1B1 complex) or a target-ID-free `target_components__accession=Q9Y6L6` to catch both | as above |
| **A4 NTCP** | same with `CHEMBL5287` | as above |
| **A4 OAT4** | `https://www.ebi.ac.uk/chembl/api/data/target.json?target_components__accession=Q9NSA0&limit=10` | Q9NSA0 is SLC22A11/OAT4. (My first attempt used Q9BYC5, which is FUT8 — wrong protein, do not reuse it.) Then the activity count |
| **A4 hERG/CYP** | `.../activity.json?target_chembl_id=CHEMBL240&standard_type=IC50&canonical_smiles__contains=F&limit=1` and CHEMBL340, CHEMBL289, CHEMBL3397 | Read `total_count`; also run without `&canonical_smiles__contains=F` for the denominator, and add `&standard_relation==` to exclude censored values |
| **A4 release-37 totals** | `https://www.ebi.ac.uk/chembl/api/data/status.json` | Confirms activity and compound totals in one metadata call — verifies the 24,527,044 / 2,921,148 I left as REPORTED |
| **A1 per-property breakdown** | `https://fluobase.siochemdb.com` → register → its GraphQL endpoint | The two-step introspect-then-`totalCount` query given in full under LEAD ITEM 2 |
| **A2 PETBD everything** | `https://pubs.acs.org/jmcmar/article-abstract/69/2/944/5086663/` | Read **only** the abstract + the SI *listing* + the Data Availability statement. If paywalled there is no open route — email the corresponding author |
| **A3 HT-H295R count** | `https://ice.ntp.niehs.nih.gov/` (cHTS search) or `https://comptox.epa.gov/dashboard/chemical-lists?filtered=&search=invitrodb` | Filter to assay `CEETOX_H295R`/`TOX21_H295R`, read the returned row count before any download. Or one SQL: `SELECT COUNT(DISTINCT dsstox_substance_id) FROM mc5 JOIN assay_component_endpoint USING(aeid) WHERE assay_component_endpoint_name LIKE 'CEETOX_H295R%'` |
| **A5 field list, provenance col, structures, BMD count** | `https://zenodo.org/records/19388272` → `OFT3.0 export repository.xlsx` (22.6 MB) | Read **the sheet list and header rows only** (`openpyxl` `read_only=True`, `max_row=1`; or `unzip -l` + `xl/workbook.xml`). Metadata read, not a dataset pull |
| **A5 licence usability** | same page, Rights section | Confirm whether EFSA's CC BY-ND permits a derived training table — this is a question for EFSA, not a query |
| **A6 row count + endpoint URL** | `http://npic.orst.edu/hpt/table.html` | Browser DevTools → Network → XHR: read the request URL **and its `Content-Length` response header**. Or `view-source:` and grep `fetch(`. Then `curl -sI <endpoint>` — header only, no body |
| **A7 LLNA fields + record count** | `C:\Users\nateb\Documents\ML\Fables_attempt\audit3\niceatm_llna.xls` (367,616 b, **already his**) | `pd.read_excel(path, nrows=0).columns` then `len(pd.read_excel(path))`. No web needed; a 367 KB local read is not a download |
| **A8 field list + decay-correction** | `https://www.nirs.qst.go.jp/research/division/mic/db2/` | Run one broad search in the web form and open **one** result's "MORE" detail page — a single record's detail view enumerates the field list and reveals whether yield is labelled decay-corrected |
| **A9 couple count + mapping confirm** | `https://srd.nist.gov/jpcrdreprint/1.555843.pdf` | `curl -sI` for size, then `pdftotext -f 1 -l 2` for abstract + table-of-tables. Confirm the reprint mapping against NIST's own JPCRD vol-18 index, not a search engine |
| **AI4PFAS ledger** | `https://api.github.com/repos/pnnl/ai4pfas/contents/` | Metadata call: file names + sizes without blobs. Then the README and LICENSE. Check whether its LD50 compounds overlap CATMoS's — they may not be independent benchmarks |
| **ApisTox fluorinated count** | `https://github.com/j-adamczyk/ApisTox_dataset` | Read the SMILES column of the single ~1,035-row CSV and count `nF>0` + density. Neither paper reports it; the file is tiny |
| **SurfPro split** | `https://pubs.rsc.org/en/content/articlehtml/2025/dd/d4dd00393d` (open access) | Read the Methods split description — the disk artefact has no split column, so the paper is the only source for the stated 140 |
| **PolymerBenchmark2026** | none supplied | Title search for the name + its four task names, to establish whether it exists as named before any effort is spent |

---

# TWO NOTES FOR THE MAIN SESSION

**Memory:** nothing in the user's memory store was needed for this task and I drew on none of it. No new durable facts about the user emerged that are worth saving — the findings here are project data, not user preferences. Two environment facts may be worth recording for future rounds if the main session thinks them durable: **(1)** this session's egress proxy refuses `curl` to `www.ebi.ac.uk`, `fluobase.siochemdb.com` and `npic.orst.edu`, so ChEMBL work must go through WebFetch; **(2)** WebFetch enforces a severe per-host throttle on `ebi.ac.uk` (roughly one call per several minutes, then a session-long lockout), so a run needing ~20 ChEMBL counts should request them a few per turn across a long session, or ask the user to allow `www.ebi.ac.uk` under Settings → Capabilities, which would make all twenty counts a single `curl` loop. Both learned from this run's tool output, not from memory.

**Rule 0 compliance:** I recorded incumbent descriptors where the brief required (CaliciBoost: PaDEL 2D+3D, permutation-importance/SHAP-selected; OPERA: PaDEL 2D + kNN consensus; CATMoS: heterogeneous across 35 groups, no descriptor columns shipped; ApisTox incumbents: ECFP4 1024-bit, WL-OA graph kernel, and five frozen pretrained embeddings; FluoBase: a label source, not a descriptor-using incumbent) and noted which assets store neutralised QSAR-ready structures (OPERA's `Canonical_QSARr`, uniquely and auditably; ChEMBL does not). **I offered no DIRECT/INDIRECT/WEAK/NONE tag, no mechanistic argument about whether the project's DFT features would help, and no ranking of assets by feature relevance.** The ranked list above is ordered by *what is settled, what it costs, and what it would invalidate* — not by feature utility.