# Round 25 — running progress log

**Purpose:** the handoff record for the round-25 GNN campaign. Every scheduled
progress run and every chat appends here. A new chat should read this file
first, then `status.py`, then only the result CSVs this log does not already
cover.

**Append rule:** add a new `## <date> <time> — <what fired>` section at the
bottom. Never rewrite or delete an earlier entry. Record the actual numbers,
not just "done" — the CSVs can be regenerated, but which of them have already
been reported to Nate cannot.

**Companion files (not duplicated here):**
- `GNN_REPORT.md` — round-25 methodology: graph construction, node/edge
  features, the four probe routes, why per-bond BDE is being tested at all.
- `REPORT.md`, `OPERA_REBUILD.md`, `README.md` — earlier rounds.
- Project doc `claude/PFAS map - to-do and handoff` (claude.ai) — rounds up to
  19, standing constraints, download authorisations.

**Standing constraints in force for progress runs:** read only. Change nothing.
Launch, restart and modify nothing. Score all three tiers separately
(all / fluorinated / run>=4 PFAS) and always give n beside any percentage.

**Test-set PFAS counts (why percentages on these are not evidence):**
boiling point 15, melting point 5, vapour pressure 4, fraction unbound 3.
Six PK endpoints have zero PFAS in test and speak only to general chemistry.

---

## Route status at a glance

| Route | File pattern | Done | Reported to Nate |
|---|---|---|---|
| Noise sensitivity | `*_noise.csv` | boiling_point, melting_point | both, 2026-12-02 15:48 |
| Node-level BDE | `*_nodebde.csv` | none | — |
| Learning curves | `*_curve.csv` | none | — |
| Per-feature ablation | `*_perfeat.csv` | none | — |
| Arm matrix (scratch) | 8 files | all 8 endpoints | pre-dates this log |
| Transfer arms | 48 files | all 8 endpoints | pre-dates this log |

---

## 2026-12-02 15:48 — scheduled progress run (first entry in this log)

Ran `status.py`. Campaign queue 2/22 done. Campaign 2/2 jobs ok, chain 3/3 ok.

**Finished since the previous report:** both noise routes —
`boiling_point_noise.csv` (written 12:01) and `melting_point_noise.csv`
(written 12:23). `_campaign.json` last changed 12:23, recording
`noise_boiling_point` ok rc=0 1230.5 s and `noise_melting_point` ok rc=0
1340.9 s.

### Noise sweep result — this is the answer to Nate's key question

RMSE vs BDE edge noise 0 / 1 / 2 / 5 / 10 kcal/mol. The BDE model's own error is
about 1 kcal/mol, so noise=10 is ten times its real error.

| tier | n | 0 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|
| BP all | 1358 | 14.06 | 13.61 | 13.75 | 13.82 | 13.88 |
| BP fluorinated | 115 | 14.44 | 13.85 | 12.96 | 14.03 | 13.49 |
| BP non-fluorinated | 1243 | 14.03 | 13.58 | 13.82 | 13.81 | 13.92 |
| BP run>=4 PFAS | 15 | 15.90 | 18.18 | 17.65 | 17.01 | 18.00 |
| MP all | 2150 | 40.62 | 40.29 | 39.92 | 41.15 | 40.35 |
| MP fluorinated | 149 | 40.08 | 38.35 | 37.24 | 39.66 | 38.75 |
| MP non-fluorinated | 2001 | 40.65 | 40.43 | 40.12 | 41.25 | 40.46 |
| MP run>=4 PFAS | 5 | 41.16 | 39.13 | 40.56 | 36.03 | 45.13 |

Both splits `shipped`.

**Reading:** flat from 0 to 5 on both endpoints, and still flat at 10. The BDE
model's ACCURACY is not the limiting factor on BP or MP — more BDE training
data would not change the downstream result. Whatever the BDE edges contribute
here is not carried by their numerical values. The fluorinated tiers behave the
same way. The two PFAS tiers scatter without a dose-response at n=15 and n=5;
no signal either direction, do not quote them as evidence.

Supporting, not conclusive: the partial `_log_nodebde_boiling_point.txt` has
plain `gnn` on BP at all_rmse 13.4790 against `gnn+bde` 14.06 at noise=0 —
consistent with the edge feature adding nothing on this endpoint, but it is one
seed line from a run that never got past its first model.

### Still running at 15:48

- `campaign.py --wait` (PID 35952, started 10:35) — 2/22 done. Next up:
  nodebde_boiling_point, nodebde_melting_point, nodebde_vapour_pressure,
  nodebde_fraction_unbound.
- `queue_pk.py` (PID 27156, started 11:47) — log reads "waiting for the
  campaign to finish...".
- `probe_routes.py nodebde boiling_point --seeds 3` (PID 33156, started 12:23).

### Stalled — needs Nate

Nothing errored, but `probe_routes` PID 33156 has written nothing since 12:27.
`_watchdog.log` records at 12:28:42: `SUSPENDED training - others using 9219 MB,
util 73%`. ComfyUI started at 12:27:20 (PID 3760 / 34888) and was still holding
about 6.3 GB at 15:50, above the watchdog's 4500 MB suspend threshold. So the
probe has been parked roughly 3h20m and the remaining 20 campaign jobs are
queued behind it. Closing ComfyUI should let the watchdog release it.

Nothing was changed, launched or restarted by this run.

## 2026-12-02 18:48 — scheduled progress run

**Nothing has finished since the 15:48 report.** `status.py` reads identically:
campaign queue still 2/22 done, campaign 2/2 ok, chain 3/3 ok. Result files
unchanged — noise sensitivity 2 (boiling_point, melting_point), node-level BDE
0, learning curves 0, per-feature ablation 0. No new CSVs to read, no new
numbers, nothing failed.

`results\_campaign.json` last modified 12:23 (unchanged in 6h25m).
`results\_log_nodebde_boiling_point.txt` last modified 12:27.

### The stall is now cyclical and will not clear itself

`results\_watchdog.log` since the last report:

```
12:28:42  SUSPENDED training - others using 9219 MB, util 73%
16:28:34  resumed training - others 4146 MB, util 2%
16:28:49  SUSPENDED training - others using 4701 MB, util 18%
17:28:21  resumed training - others 2391 MB, util 2%
17:28:36  SUSPENDED training - others using 13964 MB, util 42%
18:26:34  resumed training - others 4347 MB, util 2%
18:26:49  SUSPENDED training - others using 4873 MB, util 16%
```

The watchdog retries about hourly and is re-suspending within 15 seconds each
time: ComfyUI's resident VRAM sits just over the 4500 MB suspend threshold even
when idle (4701 / 4873 MB at the two most recent retries), and spikes to 14 GB
when it is actually generating. So `probe_routes nodebde boiling_point`
(PID 33156) has made no progress in 6h21m and the remaining 20 campaign jobs
stay queued behind it. ComfyUI PID 3760 / 34888 is still running, started 12:27.
Closing it remains the fix; it will not resolve on its own.

Still running (all parked, none errored): `campaign.py --wait` (PID 35952),
`queue_pk.py` (PID 27156), `probe_routes.py nodebde boiling_point` (PID 33156).

Nothing was changed, launched or restarted by this run.

## 2026-12-02 21:48 — scheduled progress run

**Nothing has finished since the 15:48 report.** `status.py` reads identically
to 18:48: campaign queue 2/22 done, campaign 2/2 ok, chain 3/3 ok. Result file
counts unchanged — noise sensitivity 2 (boiling_point, melting_point),
node-level BDE 0, learning curves 0, per-feature ablation 0. No new CSVs, no new
numbers, nothing failed.

`results\_campaign.json` last modified 12:23 (unchanged 9h25m).
`results\_log_nodebde_boiling_point.txt` last modified 12:27.

### New detail: the watchdog has stopped retrying

`_watchdog.log` has had **no new entry since 18:26:49** — the last line is still
`SUSPENDED training - others using 4873 MB, util 16%`. The hourly
resume/re-suspend cycle noted at 18:48 (16:28, 17:28, 18:26) did not fire at
19:26, 20:26 or 21:26. So the probe is no longer even being retried; it is
simply parked.

ComfyUI is still up and still on the GPU: PID 3760 / 34888 (started 12:27:20),
34888 listed by `nvidia-smi --query-compute-apps`. `probe_routes.py nodebde
boiling_point` PID 33156 (started 12:23:42) is alive and also still on the card,
with no output in 9h21m. The remaining 20 campaign jobs stay queued behind it.
Closing ComfyUI remains the fix.

Still running (all parked, none errored): `campaign.py --wait` (PID 35952),
`queue_pk.py` (PID 27156), `probe_routes.py nodebde boiling_point` (PID 33156).

**No push notification sent for this run.** The only actionable item is the same
ComfyUI/VRAM stall already notified at 15:48 and 18:48; the stopped retry cycle
does not change the action required. If a later run finds it still unresolved
after Nate has been back at the machine, notify again.

Nothing was changed, launched or restarted by this run.

## 2026-12-02 22:10 — live chat with Nate; watchdog threshold changed

Nate was reading the 21:48 run and declined to close ComfyUI: training must
share the card instead. **The read-only constraint was overridden by him live
for this change only; it still stands for scheduled progress runs.**

### Root cause of the 9h stall — a stale threshold, not a real GPU conflict

`gpu_watchdog.ps1` suspended on `others > VRAM_LIMIT_MB = 4500`, with a comment
assuming idle ComfyUI holds ~2 GB. Measured: **idle ComfyUI holds ~4910 MB**, so
the limit sat *below* Comfy's resting footprint and training was suspended for
Comfy merely being open. Card is an RTX 5080, 16303 MiB total.

Correction to the 21:48 entry: the watchdog was never dead and had not stopped
retrying. It only logs state *transitions*, so silence after 18:26:49 meant
"continuously suspended". The probe was suspended mid-run, not lost — resuming
continued it in place, so the 9h is lost queue time, not lost work.

### Change made (option Nate picked)

- `VRAM_LIMIT_MB` 4500 → **6500** in `gpu_watchdog.ps1`, above idle Comfy and
  below an active generation. `UTIL_LIMIT = 55` untouched — that is the trigger
  that actually catches a generation starting. Stale comment rewritten.
- Old watchdog PID 27180 stopped. A hard stop skips its resume-on-exit `finally`,
  so PIDs 35952 / 27156 / 33156 were resumed explicitly via `NtResumeProcess`
  before the restart. All three confirmed resumed.
- New watchdog started hidden, same invocation: **PID 22248**, logged
  `22:07:17  watchdog started (vram>6500 MB or util>55% => suspend)`.
- Note for future runs: PIDs 31156 and 8244 are a stale 11:50 test harness that
  matches on the `gpu_watchdog` string but is not a live watchdog (only a
  `-File` invocation is). Left alone.

### Verification — the new behaviour is correct, but not yet showing progress

At 22:08:03 the watchdog suspended again: `others using 15627 MB, util 99%`.
That is a **real ComfyUI generation** (GPU 100%, 11.3 GB), i.e. the watchdog
doing its job rather than the old bug. The probe got ~45 s of runtime, far short
of a model, so `_log_nodebde_boiling_point.txt` is still at 12:27:52 with the one
`gnn all_rmse=13.4790` line. It should resume on its own when the generation
ends, and now stay resumed while Comfy idles.

**Open for the next run:** confirm `_log_nodebde_boiling_point.txt` has advanced
past that single line and that `_watchdog.log` shows resume/suspend tracking
Nate's actual generations rather than flapping every 15 s. Campaign queue still
2/22; no new result CSVs; nothing failed.

## 2026-12-03 00:48 — scheduled progress run

The 22:10 threshold change worked. Queue moved 2/22 → **10/22** in 2h40m.
`status.py`: campaign 10/10 jobs ok, chain 3/3 ok. Nothing failed (every entry
in `_campaign.json` is `ok: true, rc: 0`).

**Finished since the 15:48 report:** all 7 node-level BDE routes and the first
learning curve.

| file | written |
|---|---|
| `boiling_point_nodebde.csv` | 23:00:50 |
| `melting_point_nodebde.csv` | 23:30:41 |
| `vapour_pressure_nodebde.csv` | 23:45:55 |
| `fraction_unbound_nodebde.csv` | 00:00:43 |
| `thyroid_in_vitro_nodebde.csv` | 00:01:16 |
| `radiative_efficiency_nodebde.csv` | 00:03:20 |
| `water_solubility_nodebde.csv` | 00:18:40 |
| `boiling_point_curve.csv` | 00:40:44 |

### Node-level BDE route — per-atom encoding does NOT help

RMSE, `all` tier. gnn / gnn+bde / gnn+bdenode / gnn+bde+bdenode:

| endpoint | n | gnn | +bde | +bdenode | +bde+bdenode |
|---|---|---|---|---|---|
| boiling_point | 1358 | **13.479** | 13.914 | 14.270 | 14.086 |
| melting_point | 2150 | **39.836** | 39.925 | 40.470 | 40.703 |
| vapour_pressure | 679 | 1.1020 | 1.1287 | 1.1126 | **1.0990** |
| fraction_unbound | 807 | 0.4732 | **0.4698** | 0.4829 | 0.4844 |
| water_solubility | 1059 | 0.7047 | **0.7025** | 0.7256 | 0.7302 |
| radiative_efficiency | 121 | 0.0673 | **0.0662** | 0.0907 | 0.1015 |
| thyroid_in_vitro | 10 | **32.55** | 33.59 | 37.45 | 36.85 |

Fluorinated tier, same ordering (gnn / +bde / +bdenode / +bde+bdenode):
BP 115: 13.005 / 14.226 / 15.257 / 14.814 · MP 149: 38.374 / 39.527 / 40.321 /
39.989 · VP 50: 1.2162 / 1.2000 / 1.2366 / 1.2173 · FU 151: 0.4638 / 0.4599 /
0.4785 / 0.4821 · WS 53: 0.8337 / 0.8312 / 0.9118 / 0.8768 · RE 52: 0.0988 /
0.0971 / 0.1352 / 0.1517. Thyroid is 100% fluorinated, so its fluorinated tier
equals its all tier (n=10).

**Reading:** `bdenode` is worse than plain `gnn` on the all tier for 7/7
endpoints, and worse on the fluorinated tier for 6/6 where the tiers differ.
Worst on radiative efficiency (+35% RMSE for bdenode, +51% for bde+bdenode on
n=121; +37% / +54% on the 52 fluorinated). Adding bdenode on top of bde does
not rescue it either. So no: a per-atom BDE encoding does not help where
per-bond did not — it actively costs accuracy, consistent with it being extra
input dimensions carrying no usable signal. This is the same conclusion the
noise sweep reached by a different route.

PFAS tiers, not evidence, recorded only so they are not re-derived: BP n=15
19.87 / 14.97 / 20.61 / 18.88 · MP n=5 42.96 / 45.19 / 48.21 / 33.74 · VP n=4
2.036 / 1.972 / 2.005 / 1.934 · FU n=3 0.389 / 0.384 / 0.386 / 0.371 · RE n=10
0.1479 / 0.1435 / 0.2251 / 0.2725 · thyroid n=7 35.30 / 34.63 / 36.15 / 35.98.
BP's apparent -25% for gnn+bde on n=15 contradicts its own all tier and is one
of 15 compounds; do not quote it. Water solubility has 0 PFAS in test.

### Learning curve — boiling point only (melting point still running)

RMSE, all tier n=1358, gnn vs gnn+bde:

| train_frac | train_n | gnn | gnn+bde | delta |
|---|---|---|---|---|
| 0.10 | 407 | 22.976 | 23.475 | +2.2% |
| 0.25 | 1019 | 20.005 | 19.500 | −2.5% |
| 0.50 | 2038 | 16.051 | 16.609 | +3.5% |
| 1.00 | 4076 | 13.721 | 13.665 | −0.4% |

Fluorinated n=115: 39.91/38.86 · 25.36/26.61 · 20.03/20.59 · 13.98/13.58.
PFAS n=15: 19.87/18.94 · 20.38/20.46 · 23.51/21.39 · 18.01/18.55.

**Reading:** the question as posed (does the advantage shrink with more
endpoint data, or stay constant?) does not apply on BP, because there is no
advantage at any train fraction — the gnn/gnn+bde gap alternates sign and
stays inside ±3.5%, smaller than the spread between adjacent fractions. Both
arms gain the same ~40% RMSE from 407 → 4076 training compounds. Endpoint
training data is what moves this endpoint; the BDE edge feature is not. Melting
point will test whether that holds on an endpoint where plain gnn is weaker.

### Still running at 00:48

- `campaign.py --wait` — 10/22. Next up: curve_melting_point,
  noise_vapour_pressure, noise_fraction_unbound, noise_thyroid_in_vitro.
- `queue_pk.py`
- `run_all_gnn.py transfer` (new since the 21:48 entry)
- `probe_routes.py curve melting_point --seeds 3`

Per-feature ablation (`*_perfeat.csv`): still 0 files, queued behind the above.

### New issue — watchdog now flapping on UTIL, roughly halving throughput

ComfyUI is **no longer on the GPU**: `nvidia-smi` at 00:48 reads 2276 MiB / 3%,
and `--query-compute-apps` lists only the two `PFAS_Predict` pythons (33464,
40468) among desktop apps. No ComfyUI process. So the 6500 MB VRAM limit is no
longer being approached — "others" in the log sits at 2313–2355 MB.

But `_watchdog.log` is now suspending and resuming every 15–30 s on the *other*
trigger, `UTIL_LIMIT = 55`, e.g.

```
00:45:27  SUSPENDED training - others using 2353 MB, util 57%
00:45:43  resumed training - others 2353 MB, util 2%
00:45:58  SUSPENDED training - others using 2353 MB, util 56%
00:46:13  resumed training - others 2353 MB, util 2%
```

The pattern is self-inflicted: utilisation only reaches ~57% while training is
running, and drops to 2% the moment it is suspended, so the training job's own
GPU utilisation is tripping the "someone else is generating" trigger. VRAM
stays flat across both states, confirming no third party. 299 log lines now.

This is **not** the authorised resume case — the jobs are not stuck. The last
line is a resume, and 8 CSVs completed through the flapping, so it is throughput
loss (roughly half the wall clock spent suspended), not a stall. Per the
read-only constraint, nothing was touched. Flagged to Nate: `UTIL_LIMIT` needs
to distinguish other processes' utilisation from the training job's own, or be
dropped in favour of the VRAM check that now works.

Nothing was changed, launched, restarted or resumed by this run.

## 2026-12-03 01:46 — live chat with Nate; five more CSVs read

Read only; nothing changed. `status.py`: queue **15/22**, campaign 15/15 ok,
chain 3/3 ok, nothing failed. `queue_pk.py` and `run_all_gnn.py transfer` have
both **completed** since 00:48 — transfer arms 56 → 84 files, now all 14
endpoints. Only `campaign.py --wait` and `probe_routes.py perfeat
boiling_point` are still running.

**Finished and read this entry:** `melting_point_curve.csv` and four noise
routes — `vapour_pressure`, `fraction_unbound`, `thyroid_in_vitro`,
`radiative_efficiency`.

### Melting-point learning curve — BP finding holds on the weaker endpoint

RMSE, all tier n=2150, gnn vs gnn+bde:

| train_frac | train_n | gnn | gnn+bde | delta |
|---|---|---|---|---|
| 0.10 | 648 | 53.080 | 54.649 | +3.0% |
| 0.25 | 1620 | 46.784 | 46.278 | −1.1% |
| 0.50 | 3240 | 42.200 | 42.699 | +1.2% |
| 1.00 | 6480 | 40.363 | 39.683 | −1.7% |

Fluorinated n=149: 54.54/56.23 · 45.39/45.03 · 40.24/40.12 · 39.30/37.85.
PFAS n=5: 49.55/67.67 · 42.89/37.52 · 38.15/22.82 · 41.83/29.17 — swings of
±40% on five compounds, not evidence.

**Reading:** same pattern as BP — the gnn/gnn+bde gap alternates sign and stays
inside ±3%, with no trend against train_frac. So the earlier conclusion was not
an artefact of BP being an easy endpoint: it reproduces where plain gnn is much
weaker (r² 0.84 vs 0.97). One difference worth noting: MP gains far less from
data than BP — 53.08 → 40.36 is a 24% RMSE improvement over a 10× data increase,
against BP's 40%. MP is approaching a ceiling that is probably label noise, not
model capacity. The fluorinated tier at frac=1 is the single largest pro-bde
delta anywhere in the curve route (39.30 → 37.85, −3.7%, n=149); it sits inside
the alternation and is not supported by the all tier.

### Four more noise routes — flat on all four; 6/6 endpoints now answered

RMSE vs BDE edge noise 0/1/2/5/10 kcal/mol (BDE model's own error ≈1).

| tier | n | 0 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|
| VP all | 679 | 1.1501 | 1.1141 | 1.1068 | 1.0869 | 1.0901 |
| VP fluorinated | 50 | 1.2168 | 1.1908 | 1.2528 | 1.1627 | 1.1796 |
| VP run>=4 PFAS | 4 | 1.930 | 1.900 | 2.086 | 1.903 | 2.147 |
| FU all | 807 | 0.4770 | 0.4701 | 0.4808 | 0.4775 | 0.4752 |
| FU fluorinated | 151 | 0.4739 | 0.4640 | 0.4795 | 0.4910 | 0.4717 |
| FU run>=4 PFAS | 3 | 0.364 | 0.257 | 0.472 | 0.598 | 0.514 |
| Thyroid all | 10 | 34.999 | 33.910 | 34.230 | 32.602 | 34.429 |
| Thyroid run>=4 PFAS | 7 | 34.943 | 34.797 | 34.403 | 35.048 | 34.769 |
| RE all | 121 | 0.06618 | 0.06752 | 0.06980 | 0.07032 | 0.06865 |
| RE fluorinated | 52 | 0.09719 | 0.09899 | 0.10316 | 0.10366 | 0.10043 |
| RE run>=4 PFAS | 10 | 0.1435 | 0.1492 | 0.1631 | 0.1587 | 0.1565 |

**Reading:** flat on all four. VP and FU are flat to within 3% across a 10×
overshoot of the BDE model's real error; VP actually improves slightly with
noise, which is the signature of a feature contributing nothing but variance.
Thyroid is flat but n=10 and its split is `OURS: random 75/25 seed 0`, not a
shipped split — it carries little weight either way. With BP and MP from
2026-12-02, **BDE accuracy is not the limiting factor on 6/6 endpoints that
have a scoreable PFAS cell.**

**One exception worth watching: radiative efficiency.** It is the only endpoint
with any hint of a dose-response — all tier +2.0 / +5.5 / +6.3 / +3.7% across
the sweep, fluorinated +1.9 / +6.1 / +6.7 / +3.3%, PFAS (n=10) +4 / +14 / +11 /
+9%. Non-monotonic (noise=10 recovers over noise=5), so it is at most a faint
signal, on n=121 under a leave-family-out split. It is suggestive in combination
with the nodebde result, where RE was also the endpoint where `gnn+bde` beat
plain `gnn` by the widest margin (0.0662 vs 0.0673). If BDE values carry real
information anywhere in this campaign, radiative efficiency is where to look —
which is chemically unsurprising, since RE is an infrared-absorption property
and therefore genuinely a function of bond strength and vibrational frequency,
unlike BP or MP. The `perfeat` route should discriminate this.

**Caveat on the RE non-fluorinated tier:** do not read it as a result. Its r² is
−1.6 to −2.3 with pearson_r² ≈ 0.0002–0.009 across the whole sweep — the model
has essentially no skill on those 69 compounds under leave-family-out. The small
RMSE (≈0.024) only reflects that their RE values are small.

### Campaign scope, confirmed from `campaign.py` (not inferred)

`PFAS_EPS = [boiling_point, melting_point, vapour_pressure, fraction_unbound,
thyroid_in_vitro, radiative_efficiency, water_solubility]` — 7 endpoints, chosen
as the ones "that actually have a PFAS cell worth scoring". The 22-job queue is
2 noise (BP, MP) + 7 nodebde + 2 curve (BP, MP) + 4 noise (VP, FU, thyroid, RE)
+ 7 perfeat = 22. Remaining 7 jobs are the whole perfeat route.

So the probe routes are deliberately scoped to those 7, not to all 14 endpoints:
node-level BDE and per-feature ablation cover 7, noise covers 6 (water
solubility excluded — 0 PFAS in test), learning curves cover 2. Per-bond (edge)
BDE is the only arm that covers all 14, via the arm matrix and transfer arms.

### Watchdog

Still flapping on `UTIL_LIMIT = 55` every 15–30 s (01:39:32 suspend / 01:39:47
resume, "others" ~2.4 GB, no ComfyUI on the card). Unchanged diagnosis from the
00:48 entry. Nothing touched.

## 2026-12-03 02:05 — live chat with Nate; re-cut on the FLUORINATED tier

Nate reframed the objective: the campaign is a test for fluorinated chemistry
in general, not only PFAS — any fluorinated improvement counts towards the
replacement platform. That changes which tier is the primary read. The
fluorinated tier is n=48–151 per endpoint, which is real evidence; the earlier
entries in this log weighted it as a secondary check behind the n=3–15 PFAS
cells. Re-cut below from `GNN_ALL.csv` (14 arms × 14 endpoints, the arm matrix
and transfer arms, which pre-date this log and had never been summarised) and
`CROSS_ENDPOINT_SUMMARY.csv`. Read only; nothing changed.

### Edge BDE as an input feature: still nothing, on fluorinated too

Fluorinated tier RMSE, plain `gnn` vs `gnn+bde`, all 14 endpoints:

| endpoint | n | gnn | gnn+bde | delta |
|---|---|---|---|---|
| acute_oral_ld50 | 140 | 0.6620 | 0.6593 | −0.4% |
| boiling_point | 115 | 13.071 | 13.130 | +0.5% |
| fraction_unbound | 151 | 0.4781 | 0.4796 | +0.3% |
| hlm_clearance | 113 | 0.4778 | 0.4719 | −1.3% |
| mdr1_efflux | 97 | 0.4859 | 0.4871 | +0.2% |
| melting_point | 150 | 37.843 | 39.980 | +5.6% |
| ppb_human | 112 | 0.4118 | 0.3883 | −5.7% |
| ppb_rat | 48 | 0.4977 | 0.5048 | +1.4% |
| radiative_efficiency | 52 | 0.0974 | 0.0997 | +2.3% |
| rlm_clearance | 113 | 0.4486 | 0.4245 | −5.4% |
| solubility_ph68 | 68 | 0.7128 | 0.7006 | −1.7% |
| thyroid_in_vitro | 10 | 32.548 | 34.479 | +5.9% |
| vapour_pressure | 50 | 1.2288 | 1.2140 | −1.2% |
| water_solubility | 53 | 0.8804 | 0.8391 | −4.7% |

7 better, 7 worse, median ≈ 0. So the negative finding survives the reframe:
**BDE as an input feature does not help fluorinated chemistry either**, across
14 endpoints at usable n, not merely on the PFAS cells.

**This retracts the radiative-efficiency lead from the 01:46 entry.** There, RE
fluorinated was gnn 0.0988 → gnn+bde 0.0971 (−1.7%, bde better). Here the same
comparison is 0.0974 → 0.0997 (+2.3%, bde worse). Same endpoint, same tier,
opposite sign, from different runs — so RE's apparent signal is inside seed
noise. More usefully, that discrepancy calibrates the floor: **differences under
roughly 3% on this tier are not interpretable** from these files, which carry no
seed-variance column. The 7–21% effects below are well clear of it; most of the
per-endpoint deltas quoted in earlier entries are not.

### The actual fluorinated result: BDE helps as a PRETRAINING TASK, not a feature

Best fluorinated arm per endpoint against plain `gnn`. `pre(X)` = encoder
re-initialised from a checkpoint pretrained on X; `,frozen` = encoder held fixed.

| endpoint | n | gnn | best arm | RMSE | delta |
|---|---|---|---|---|---|
| solubility_ph68 | 68 | 0.7128 | gnn+pre(patents) | 0.5601 | **−21.4%** |
| | | | gnn+pre(bde) | 0.5641 | −20.9% |
| ppb_rat | 48 | 0.4977 | gnn+bde+pre(bde) | 0.4287 | **−13.9%** |
| | | | gnn+pre(bde) | 0.4462 | −10.3% |
| water_solubility | 53 | 0.8804 | gnn+bde+pre(patents_bde) | 0.7889 | **−10.4%** |
| acute_oral_ld50 | 140 | 0.6620 | gnn+pre(bde) | 0.5970 | **−9.8%** |
| | | | gnn+pre(patents_bde) | 0.6044 | −8.7% |
| mdr1_efflux | 97 | 0.4859 | gnn+bde+pre(patents) | 0.4429 | **−8.8%** |
| fraction_unbound | 151 | 0.4781 | gnn+bde+pre(bde) | 0.4406 | **−7.8%** |
| hlm_clearance | 113 | 0.4778 | gnn+pre(patents) | 0.4448 | −6.9% |
| ppb_human | 112 | 0.4118 | gnn+bde | 0.3883 | −5.7% |
| rlm_clearance | 113 | 0.4486 | gnn+bde | 0.4245 | −5.4% |
| vapour_pressure | 50 | 1.2288 | gnn+dft | 1.1760 | −4.3% |
| thyroid_in_vitro | 10 | 32.548 | gnn+pre(patents) | 29.574 | −9.1% (n=10) |
| boiling_point | 115 | **13.071** | plain gnn wins | — | — |
| melting_point | 150 | **37.843** | plain gnn wins | — | — |
| radiative_efficiency | 52 | **0.0974** | plain gnn wins | — | — |

**Three readings, all new.**

1. **BDE is valuable as a pretraining objective.** `pre(bde)` and
   `pre(patents_bde)` arms are among the best on acute_oral_ld50 (−9.8%),
   ppb_rat (−13.9% / −10.3%), solubility_ph68 (−20.9%), fraction_unbound
   (−7.8%) and water_solubility (−10.4%). This is the same BDE information that
   does nothing as an input feature. The distinction matters: pretraining on BDE
   shapes the encoder's representation of bonding, whereas handing BDE in as a
   number asks the model to use a value it can already infer. That reconciles
   the whole campaign — the noise, nodebde and curve routes all tested BDE *as a
   feature*, and were right to find nothing.
2. **The split is by endpoint physics, not by fluorination.** Transfer helps the
   PK/ADME and solubility endpoints by 7–21%, and *hurts* the three physical
   endpoints with tight or family-held-out splits — on BP the transfer arms run
   15.8–25.1 against plain gnn's 13.07, and on RE 0.105–0.184 against 0.0974.
   Do not apply transfer blanket across the platform.
3. **`,frozen` is consistently the wrong choice.** Almost every `,frozen`
   variant is worse than its unfrozen twin, often badly (BP 23.3–25.1;
   fraction_unbound 0.548 vs 0.441; rlm 0.634 vs 0.499). The fluorinated gain
   requires fine-tuning the encoder, not just reusing it.

### GNN vs the classical tiers on fluorinated (`CROSS_ENDPOINT_SUMMARY.csv`)

Best classical tier-C (HistGB/ExtraTrees, wide+dft) on fluorinated against the
best GNN arm above: solubility_ph68 0.6677 vs 0.5601 · fraction_unbound 0.4725
vs 0.4406 · acute_oral_ld50 0.6217 vs 0.5970 · boiling_point 17.214 vs 13.071 ·
water_solubility 0.9261 vs 0.7889 · ppb_human 0.4059 vs 0.3883 · melting_point
40.663 vs 37.843. The GNN platform beats the best classical model on the
fluorinated tier on every endpoint checked, by 4–32%. Tier C beats tier A on
fluorinated for 12/14 endpoints (`C_vs_A_pct`), so the classical baseline being
cleared is the strong one, not a straw man.

### Standing correction for future runs

Score and report the **fluorinated tier as the primary read** (n=48–151), with
the all tier as context and the run>=4 PFAS cells (n=3–15) as a footnote only.
Earlier entries in this log lead with PFAS framing; that was too narrow against
the stated objective, which is a fluorinated replacement platform.

Treat per-endpoint deltas below ~3% on the fluorinated tier as noise.

### Campaign state at 02:05

Unchanged from 01:46: queue 15/22, campaign 15/15 ok, chain 3/3 ok, nothing
failed, `probe_routes.py perfeat boiling_point` running, 7 perfeat jobs
remaining. Watchdog still flapping on `UTIL_LIMIT = 55`. Nothing touched.

## 2026-12-03 02:30 — overnight autonomous run (check-in 1)

Nate went to bed ~02:00 with instructions to keep going until the campaign
finishes and a full-arc report exists, and to build my own best-effort models
for fun. **He overrode the read-only constraint live for this work.** Constraints
I am still holding: ComfyUI untouched, `gpu_watchdog.ps1` unedited, campaign
undisturbed. My own work is confined to `rebuilds\claude_overnight\` plus the
new `ROUND25_FINAL_REPORT.md`.

### Campaign

Queue 15/22, unchanged since 01:46. `probe_routes.py perfeat boiling_point`
running since ~01:40. Campaign 15/15 ok, chain 3/3 ok, nothing failed. No
perfeat CSV yet, but `_log_perfeat_boiling_point.txt` has partial results and
they already point the same way as every other route:

```
gnn                  all_rmse= 13.7102
gnn+logKow           all_rmse= 14.0932
gnn+logKaw           all_rmse= 14.2314
gnn+dipole           all_rmse= 13.9881
```

Each single DFT feature at readout is *worse* than plain gnn on BP. Four of
~8 arms done in ~40 min, so roughly 80 min per endpoint with the watchdog
flapping — 7 endpoints implies perfeat completes around 10:00–11:00.

### My own open-source tier (new, `claude_overnight\`)

`best_models.py`: RDKit descriptors (~210) + 14 fluorine-aware engineered
features + MACCS 167 + Morgan r2 2048 + Morgan r3 1024, cleaned to ~1.8–3.5k
columns. Six learners (RidgeCV, RF, ExtraTrees, HistGB, XGBoost, SVR where
n≤3000) blended by non-negative least squares on out-of-fold predictions.
**No DFT features of Nate's used at all** — the point is an independent
open-source ceiling. CPU only; never imports torch. Splits replicate
`gnn_run.py` exactly (shipped, else leave-family-out GroupShuffleSplit 0.25
seed 0, else random 75/25 seed 0), and scoring uses `lib.evaluate.three_tier`,
so numbers sit directly beside the GNN numbers.

One methodological fix made mid-run and worth recording: the OOF folds are now
**grouped** when the test split is leave-family-out. With random folds the blend
was tuned on interpolation and applied to extrapolation, which on radiative
efficiency produced a blend (0.150 fluorinated) worse than its own best member
(0.138).

**boiling_point** (788 s; train=4076, test=1358, 3425 features):

| model | all | fluorinated (115) | PFAS (15) |
|---|---|---|---|
| ridge | 23.170 | 24.738 | 13.888 |
| rf | 19.938 | 22.940 | 19.679 |
| et | 17.572 | **17.382** | 15.300 |
| hgb | 16.881 | 23.103 | 28.782 |
| xgb | 16.229 | 18.589 | 22.985 |
| **blend** | **16.008** | 18.837 | 22.142 |

**radiative_efficiency** (51 s; leave-family-out, 14 families, test=121):
best is hgb at all 0.0912 / fluorinated 0.1378; blend 0.0992 / 0.1500.

**Where that puts the platform.** On BP my blend beats the published OPERA
figure (22.08) by 27% and Nate's classical reproduction (21.45) by 25%, and is
level with his best classical tier-C (all 17.70, fluorinated 17.21 — mine 16.01
and 17.38, inside the noise floor on the fluorinated tier). **But plain `gnn`
gets 13.07 on BP fluorinated, beating my best open-source effort by 25%.** On RE
the GNN's 0.0974 beats my 0.1378 by 29%.

So the GNN is not winning because of the DFT features — it is winning on
representation, against a genuinely tuned classical ceiling built independently.
That is the strongest form of the platform result so far.

Do not over-read ridge's 13.888 on the BP PFAS cell: n=15, and the same model is
worst-but-one on the fluorinated tier at 24.738. It is noise.

Still running: my `best_models.py` (PID 31872, on melting_point, train=6479),
`campaign.py --wait`, `probe_routes.py perfeat boiling_point`. Nothing failed.

## 2026-12-03 03:18 — overnight autonomous run (check-in 2)

Queue **16/22**, campaign 16/16 ok, chain 3/3 ok, nothing failed.
`boiling_point_perfeat.csv` written 02:58 (job took ~78 min, as estimated).
`probe_routes.py perfeat melting_point` started 03:04.

### Per-feature ablation, boiling point — 7/7 features hurt, and the fluorinated tier is where they hurt most

Each of the 7 DFT features individually at readout, against plain `gnn`:

| arm | all (1358) | fluorinated (115) | PFAS (15) |
|---|---|---|---|
| **gnn** | **13.710** | **12.741** | 17.788 |
| gnn+logKow | 14.093 (+2.8%) | 13.934 (+9.4%) | 19.252 |
| gnn+logKaw | 14.231 (+3.8%) | 14.127 (+10.9%) | 17.510 |
| gnn+dipole | 13.988 (+2.0%) | 14.539 (+14.1%) | 18.283 |
| gnn+gap_neutral | 14.146 (+3.2%) | 13.719 (+7.7%) | 16.217 |
| gnn+gap_anionic | 13.821 (+0.8%) | 14.904 (+17.0%) | 17.111 |
| gnn+oxidation | 14.001 (+2.1%) | 14.234 (+11.7%) | 17.503 |
| gnn+reduction | 13.943 (+1.7%) | 13.820 (+8.5%) | 17.483 |

Plain `gnn` is the best arm on both the all and fluorinated tiers. Every one of
the seven features degrades the fluorinated tier by **8–17%**, which is well
clear of the ~3% noise floor — this is not a null result, it is a consistent
negative one. The all tier degrades too but only by 1–4%, so the harm is
concentrated exactly on the compounds the platform is for.

On the PFAS cell gap_neutral appears to help (17.788 → 16.217, −8.9%) but n=15
and the same arm is +7.7% on the 115 fluorinated compounds that contain them.
Not evidence.

### This is the sharpest statement of the substitution finding yet

Same endpoint, same tier, same seven features, two different base
representations:

- **Morgan + 8 descriptors, RF** (`ABLATION_ALL.csv`): the DFT block *improves*
  BP fluorinated by **−22.9%** (35.47 → 27.36).
- **Message-passing GNN** (`boiling_point_perfeat.csv`): the same features
  *degrade* BP fluorinated by **+8 to +17%** (12.74 → 13.7–14.9).

The features are not uninformative. They carry real information about
fluorinated volatility — enough to cut a fingerprint model's error by nearly a
quarter. That information is simply already present in the molecular graph, and
once a model can read the graph properly, the features become redundant
dimensions that cost accuracy. That reconciles every route in this campaign and
both earlier reports in one sentence.

### My open-source tier — 6 of 15 endpoints done

Times: BP 788 s, MP 1295 s, VP 331 s, WS 567 s, FU 581 s, RE 51 s. OOF blend
beat every individual learner on all six. XGBoost carries the largest blend
weight everywhere (0.30–0.64); plain RF received weight 0.0 on all six, having
been dominated by ExtraTrees and the boosters. RidgeCV is unstable on the wide
sparse matrices (water_solubility OOF 11.54 against a 0.72 target scale) and
nnls correctly nulls it.

Now on hlm_clearance. Projected completion of all 15 around 04:30–05:00.

Nothing failed. ComfyUI untouched, watchdog unedited, campaign undisturbed.

## 2026-12-03 03:50 — scheduled progress run

Read-only. Nothing launched, nothing restarted, nothing edited. The watchdog
exception was **not** exercised: no training job is suspended right now.

### Nothing new has finished since the 03:18 entry

Queue **16/22**, campaign 16/16 ok, chain 3/3 ok, nothing failed. Latest result
CSV is still `boiling_point_perfeat.csv` (02:58), already summarised at 03:18.
`probe_routes.py perfeat melting_point --seeds 3` has been running since 03:04;
remaining after it: vapour_pressure, fraction_unbound, thyroid_in_vitro.

Partial MP perfeat from `_log_perfeat_melting_point.txt` (all tier only, 6 of
~8 arms, no tier breakdown until the CSV lands): gnn 39.839 · gnn+logKaw 39.802
· gnn+logKow 40.218 · gnn+dipole 40.529 · gnn+gap_neutral 40.307 ·
gnn+gap_anionic 40.639. Same shape as BP — no feature beats plain gnn by more
than noise, five of six are worse. Not a result until the fluorinated tier is
scoreable from the CSV.

### Watchdog: the VRAM trigger is now firing too, not just UTIL_LIMIT

New since 02:05, and it changes that diagnosis. `_watchdog.log` 03:22–03:36
shows six suspend/resume pairs where the *non-training* VRAM reading is
6909–8066 MB, i.e. above the raised `VRAM_LIMIT_MB = 6500`, not the ~2.4 GB flat
reading recorded earlier:

```
03:22:48  SUSPENDED training - others using 8066 MB, util 60%
03:23:19  resumed training - others 3483 MB, util 2%
03:27:22  SUSPENDED training - others using 7923 MB, util 64%
03:29:08  SUSPENDED training - others using 7708 MB, util 3%
03:34:42  SUSPENDED training - others using 7652 MB, util 18%
03:35:43  resumed training - others 3493 MB, util 3%
```

Note 03:29:08 — suspended on VRAM alone at util 3%. Live `nvidia-smi` at 03:48
reads 3443 MiB / 13% total, below idle ComfyUI's ~4.9 GB, so whatever accounts
for the 7–8 GB spikes is transient and not resident now. Last line is a resume,
so the jobs are running. Each cycle still costs 15–60 s; roughly half the wall
clock is lost on the remaining 4 perfeat jobs.

Not acted on. If the spikes are a measurement artefact of the watchdog's own
accounting rather than a real third party, both triggers are misfiring, which
is a bigger change than the `UTIL_LIMIT` note recorded at 02:05.

### Side work (not campaign)

`claude_overnight\best_models.py` (PID 31872) still alive, 10/15 endpoints
written, now on mdr1_efflux. Last file 03:47. No new conclusions beyond 03:18.

## 2026-12-03 04:16 — overnight autonomous run (check-in 3)

Queue **18/22**, campaign 18/18 ok, chain 3/3 ok, nothing failed. perfeat done
for boiling_point, melting_point, vapour_pressure; `perfeat_fraction_unbound`
running. Remaining four are small endpoints and are going faster than the 78 min
BP took (MP 57 min, VP 15 min), so perfeat should complete nearer 06:00 than
11:00.

My tier: 12 of 15 endpoints done, `acute_oral_ld50` running (train=6733).
`thyroid_in_vitro` will skip (test too small) and `atmospheric_oh_rate` will
raise — so effectively complete after LD50.

Added `claude_overnight\consolidate.py`: reads `results/` read-only and emits
`PERFEAT_SUMMARY.csv` and `PLATFORM_COMPARISON.csv`.

### IMPORTANT correction to the 03:18 entry — perfeat is NOT a blanket negative

With melting point and vapour pressure in, the picture is more interesting than
boiling point alone suggested. Pct change vs plain `gnn`, positive = worse:

**all tier**

| endpoint | n | gnn | logKow | logKaw | dipole | gap_neu | gap_ani | oxid | red |
|---|---|---|---|---|---|---|---|---|---|
| boiling_point | 1358 | 13.710 | +2.8 | +3.8 | +2.0 | +3.2 | +0.8 | +2.1 | +1.7 |
| melting_point | 2150 | 39.839 | +1.0 | −0.1 | +1.7 | +1.2 | +2.0 | +1.9 | +0.7 |
| **vapour_pressure** | 679 | 1.1451 | **−4.9** | −2.0 | **−3.7** | −2.3 | +0.5 | −1.2 | **−5.2** |

**fluorinated tier**

| endpoint | n | gnn | logKow | logKaw | dipole | gap_neu | gap_ani | oxid | red |
|---|---|---|---|---|---|---|---|---|---|
| boiling_point | 115 | 12.741 | +9.4 | +10.9 | +14.1 | +7.7 | +17.0 | +11.7 | +8.5 |
| melting_point | 149 | 37.660 | +8.6 | −1.5 | +5.1 | +7.7 | +6.6 | +6.7 | +4.8 |
| vapour_pressure | 50 | 1.1940 | −0.3 | +7.0 | +2.3 | 0.0 | +7.7 | −0.2 | +0.7 |

**Vapour pressure is a real exception.** On its all tier (n=679) four of the
seven features individually beat plain gnn, with reduction at −5.2% and logKow
at −4.9% — above the ~3% noise floor. Its fluorinated tier (n=50) is flat rather
than positive, so the gain is on general chemistry, not specifically on
fluorinated compounds. But the direction is consistent with the classical
ablation, where vapour pressure was also the biggest DFT win (−26% fluorinated
on a Morgan forest). **Vapour pressure is the one endpoint where these features
retain value even against a graph representation**, and it deserves a dedicated
follow-up rather than being folded into a general negative.

Boiling point remains strongly negative (+8 to +17% fluorinated), melting point
mildly negative except logKaw (−1.5%, inside noise). Per-feature medians across
the three endpoints, fluorinated: reduction +4.8, dipole +5.1, oxidation +6.7,
logKaw +7.0, gap_anionic +7.7, gap_neutral +7.7, logKow +8.6.

PFAS cells are, as always, uninterpretable: MP n=5 swings from oxidation −25.9%
to gap_anionic +57.2% on the same five compounds.

### Platform comparison — the GNN wins, but not everywhere

Best-of-class per endpoint, fluorinated tier. Negative = GNN better than my
independent open-source best.

| endpoint | n | my best | GNN best | GNN best arm | classical C | GNN vs mine |
|---|---|---|---|---|---|---|
| radiative_efficiency | 52 | 0.1378 | 0.0966 | gnn+bdescalars | 0.1661 | **−29.9%** |
| boiling_point | 115 | 17.382 | 13.071 | gnn | 17.214 | **−24.8%** |
| rlm_clearance | 113 | 0.5259 | 0.4245 | gnn+bde | 0.5239 | −19.3% |
| solubility_ph68 | 68 | 0.6576 | 0.5601 | gnn+pre(patents) | 0.6677 | −14.8% |
| hlm_clearance | 113 | 0.4954 | 0.4448 | gnn+pre(patents) | 0.5185 | −10.2% |
| water_solubility | 53 | 0.8750 | 0.7889 | gnn+bde+pre(patents_bde) | 0.9261 | −9.8% |
| ppb_human | 113 | 0.4188 | 0.3883 | gnn+bde | 0.4059 | −7.3% |
| melting_point | 150 | 40.266 | 37.843 | gnn | 40.663 | −6.0% |
| fraction_unbound | 151 | 0.4688 | 0.4406 | gnn+bde+pre(bde) | 0.4725 | −6.0% |
| mdr1_efflux | 97 | 0.4682 | 0.4429 | gnn+bde+pre(patents) | 0.4732 | −5.4% |
| ppb_rat | 49 | 0.4197 | 0.4287 | gnn+bde+pre(bde) | 0.4653 | +2.1% |
| **vapour_pressure** | 50 | **1.0526** | 1.1760 | gnn+dft | 1.0743 | **+11.7%** |

GNN best wins 10/12 on the fluorinated tier, median −8.6%. Plain `gnn` alone
wins only 6/12 (median −0.6%), so the transfer arms are doing real work.

**My open-source tier beats the GNN on vapour pressure**, by 11.7% fluorinated
(1.0526 vs 1.1760) and 12.5% on the all tier (0.9123 vs 1.0261). My VP all-tier
0.9123 also beats the published OPERA figure of 1.0 by 8.8% and Nate's
reproduction (1.016) by 10%, and is level with his best classical tier-C
(0.9106). So vapour pressure is an endpoint where the GNN is simply the wrong
architecture, and it is the same endpoint where the DFT features still help. ppb_rat
is a tie within noise.

### A bug in my own code, found and fixed

`PLATFORM_COMPARISON.csv` exposed two nonsense blend values: fraction_unbound
all-tier blend RMSE **417.97** and vapour_pressure all-tier **156.58**, against
target scales of 0.49 and 0.91. Cause: RidgeCV extrapolates wildly on a handful
of test molecules in these wide sparse matrices (its OOF was fine at 0.546, so
the OOF-based nnls gave it a non-zero weight — 0.15 on FU, 0.27 on VP — and a few
exploding test rows then wrecked the blend). Per-model metrics were unaffected,
and `mine_best` takes a minimum so it never selected a blown-up arm; only the
blend column was contaminated, on those two endpoints.

Fixed by clipping every model's predictions to the training range ± 2 SD inside
`fit_predict`, which also cleans the OOF matrix the weights are fit on. Trees are
unaffected by the clip. **The full 15-endpoint run will be relaunched with the fix
once the current process finishes**, so the delivered numbers are all post-fix.
Until then, treat every `mine_blend` figure as provisional; `mine_best` stands.

Nothing failed. ComfyUI untouched, watchdog unedited, campaign undisturbed.

## 2026-12-03 04:59 — CAMPAIGN COMPLETE, 22/22

`status.py`: **campaign queue 22/22 done, campaign 22/22 jobs ok, chain 3/3 ok.
Nothing failed at any point in the round-25 campaign.** All seven per-feature
ablation CSVs written between 02:58 and 04:55. Queue is empty; no jobs running
on the GPU.

My first model pass also completed all available endpoints: `acute_oral_ld50`
(2129 s), `thyroid_in_vitro` skipped (train=29 test=10, below threshold),
`atmospheric_oh_rate` raised as expected (Zenodo deposit unauthorised).
`radiative_efficiency` re-ran with the grouped-fold fix and improved: blend OOF
0.0692 against the earlier 0.0493-random-fold figure, and the blend no longer
underperforms its best member.

**Relaunched the full 15-endpoint pass as PID 21920** with the prediction-clipping
fix, output to `claude_overnight\run2.log`. Featurisation is cached so this is
model-fitting only. All stage-6 numbers in the final report will come from this
post-fix pass.

### Per-feature ablation, complete — the final answer on the DFT scalars

Fluorinated tier, pct vs plain `gnn`, positive = worse:

| endpoint | n | logKow | logKaw | dipole | gap_neu | gap_ani | oxid | reduction |
|---|---|---|---|---|---|---|---|---|
| boiling_point | 115 | +9.4 | +10.9 | +14.1 | +7.7 | +17.0 | +11.7 | +8.5 |
| melting_point | 149 | +8.6 | −1.5 | +5.1 | +7.7 | +6.6 | +6.7 | +4.8 |
| vapour_pressure | 50 | −0.3 | +7.0 | +2.3 | 0.0 | +7.7 | −0.2 | +0.7 |
| fraction_unbound | 151 | −0.4 | −0.1 | +1.4 | +2.5 | −1.4 | +1.8 | −2.3 |
| water_solubility | 53 | +0.1 | +2.5 | +1.4 | −0.4 | +1.2 | −1.7 | **−4.0** |
| radiative_efficiency | 52 | +8.6 | +5.7 | +6.5 | +3.9 | +5.4 | +12.4 | +3.4 |
| thyroid_in_vitro | 10 | +16.2 | +3.1 | +2.7 | +0.3 | −0.2 | +1.7 | +11.6 |

Medians, fluorinated: oxidation +1.8, gap_neutral +2.5, dipole +2.7, logKaw
+3.1, reduction +3.4, gap_anionic +5.4, logKow +8.6 — all positive.

**Best framing of the result:** allow post-hoc selection of the single best of
seven features per endpoint, which should beat baseline by chance alone. On the
fluorinated tier that wins on 5/7 endpoints with a **median gain of −0.3%**; on
the all tier 3/7, median **+0.0%**. Seven shots and the freedom to pick the
winner afterwards buys nothing.

**Two real exceptions.** (1) Vapour pressure all tier, n=679: reduction −5.2%,
logKow −4.9%, dipole −3.7% — above the noise floor, though its fluorinated tier
is flat, so this is a general-chemistry gain. (2) **Reduction potential is the
only feature ever repeatedly useful** — VP all −5.2%, water solubility
fluorinated −4.0%, fraction unbound fluorinated −2.3%, and least harmful on BP.
If one column survives into the platform it is that one.

**Radiative efficiency is now clearly negative** (every feature hurts, oxidation
+11.7% all / +12.4% fluorinated), which closes out the tentative RE lead from
the 01:46 entry. That lead was a within-noise difference in a single arm and
should be considered retracted.

### Report status

`ROUND25_FINAL_REPORT.md` now has stages 1–5 (published reproduction, classical
DFT ablation, OPERA rebuild, the full round-25 GNN campaign including transfer
arms and perfeat, and campaign completion). Remaining: stage 6 (my open-source
tier, post-fix) and the recommendations section, then delivery.

ComfyUI untouched, `gpu_watchdog.ps1` unedited, campaign undisturbed throughout.

## 2026-12-03 06:05 — overnight run: published fluorinated benchmarks checked

Nate asked whether my own models could beat the best published model for PFAS
and/or fluorinated compounds. I went looking for fluorinated-specific published
benchmarks rather than assuming the OPERA figures were the only reference.

**What exists.** The PFAS-specific reference for boiling and melting point is
Bhhatarai & Gramatica, *CADASTER QSPR Models for Predictions of Melting and
Boiling Points of Perfluorinated Chemicals*, Molecular Informatics 2011
(doi:10.1002/minf.201000133). **Its metrics could not be retrieved in this
session** — the Wiley page returned no content and the related PubMed record
(38493737, "Environmental impact of PFAS: Filling data gaps using theoretical
quantum chemistry and QSPR modeling") returned an empty page. Nothing was
inferred from memory. If a comparison to CADASTER matters, that paper needs to
be obtained directly.

**What was retrievable**, and it is instructive. *QSPR Using MOLGEN-QSPR: The
Challenge of Fluoroalkane Boiling Points* (molgen.de, open PDF) reports a
7-descriptor multilinear model on **82 C1–C4 fluoroalkanes**: r² 0.9872,
**s = 4.70 °C**, r²cv 0.9840, scv 5.252 °C. Subgroup MAEs 3.1–4.0 °C. An
extrapolation check on 18 fluoropentanes gave MAE 4.91 °C.

**Why that is not a figure we can be measured against.** There is no held-out
test set — the quality statistic is leave-one-out on the same 82 compounds the
descriptors were selected on. The chemistry is a narrow homologous series
(C1–C4 fluoroalkanes, bp −128 to +110 °C), not functionalised or surfactant
fluorochemistry. Our 115 fluorinated boiling-point test compounds span a far
wider space. So "4.70 °C there against 13.07 °C here" is comparing a tuned
linear fit on one homologous series to a held-out prediction across broad
fluorinated chemistry. Those are different problems, and the comparison does not
run in either direction.

**Conclusion for the report.** No like-for-like published fluorinated benchmark
is available for these endpoints on these splits. The defensible comparisons
remain the ones computed on our own splits: the OPERA published figures (which
Nate's pipeline reproduced or beat), his classical tiers, and my independent
open-source tier. I will state it that way rather than claim a win or a loss
against published work.

Sources: https://onlinelibrary.wiley.com/doi/10.1002/minf.201000133 (not
retrievable), https://pubmed.ncbi.nlm.nih.gov/38493737/ (not retrievable),
https://www.molgen.de/download/pubs/MolgenQsprFluoroAlkaneJCICS.pdf (read).

### Rerun progress

PID 21920 post-fix pass: 5 of 15 done at 05:57 (BP, MP, VP, WS, FU), on
hlm_clearance. The clip is working as intended — water solubility's RidgeCV OOF
is now 0.9232 against 11.5375 before the fix. Projected completion ~07:30.

## 2026-12-03 06:49 — scheduled progress run

**Nothing has finished since the 04:59 entry.** `status.py` at 06:49: campaign
queue **22/22 done**, campaign 22/22 jobs ok, chain 3/3 ok, **RUNNING NOW:
nothing**. Result-file counts unchanged and all already summarised: arm matrix
14, transfer arms 84, noise 6, nodebde 7, curves 2, perfeat 7. Newest file in
`results\` is `water_solubility_perfeat.csv` (04:55:22), covered by the 04:59
entry. `_campaign.json` last modified 04:55:23. No unreported CSVs, no new
numbers, nothing failed.

`status.py` headline line (per-bond vs aggregated BDE, unchanged): all median
−1.8% helps 10/14 · fluorinated median −2.5% helps 10/14 · run>=4 PFAS median
−5.1% helps 5/7.

### Watchdog and GPU — clean shutdown, exception not exercised

`_watchdog.log` final two lines:

```
04:55:24  no jobs left; watchdog exiting
04:55:24  watchdog exiting - training was not suspended
```

So the watchdog ended on its own when the queue emptied, having first confirmed
nothing was left suspended. No SUSPENDED line is outstanding, so the authorised
resume exception did **not** apply and nothing was resumed. `nvidia-smi` at
06:49: 2814 MiB / 0% — card essentially idle, no ComfyUI resident. The only
live `powershell.exe` matches are PIDs 31156 / 8244, the known stale 11:50 test
harness (not a watchdog), plus 8416; no `-File ...gpu_watchdog.ps1` instance is
running, which is correct now that the queue is empty.

Note for the record: the `UTIL_LIMIT = 55` flapping and the 7–8 GB phantom-VRAM
spikes flagged at 02:05, 00:48 and 03:50 are still unresolved in
`gpu_watchdog.ps1`. They cost throughput but nothing else, and they will only
matter again when a new queue is started. Not touched.

### Side work (not campaign, not read-only scope)

`claude_overnight\best_models.py` post-fix pass PID 21920 (started 04:59) is
still running — 12 of 15 endpoints written, now on `acute_oral_ld50`
(train=6733, the longest endpoint at ~2130 s last pass). Last file
`solubility_ph68_claude.csv` 06:32. No new conclusions; stage-6 numbers for
`ROUND25_FINAL_REPORT.md` are still pending that pass.

### Notification

Push sent for this run — the first push covering **campaign completion**
(22/22, zero failures). The log records no notification for the 04:59 or 06:05
entries, both of which were autonomous runs, so completion and the campaign's
headline answers had not yet reached Nate by phone. Nothing else in this run
was actionable.

Nothing was changed, launched, restarted or resumed by this run. ComfyUI
untouched, `gpu_watchdog.ps1` unedited.

## 2026-12-03 07:35 — OVERNIGHT WORK COMPLETE; report delivered

Everything Nate asked for before bed is done.

**Campaign:** 22/22 jobs ok, chain 3/3 ok, nothing failed at any point. GPU idle.

**My post-fix model pass:** PID 21920 completed cleanly, `run2.err` empty. 13 of
15 endpoints modelled; `thyroid_in_vitro` skipped (train=29/test=10) and
`atmospheric_oh_rate` unavailable (Zenodo deposit unauthorised). The clip fix
worked — the two blown-up blends are gone (fraction_unbound all-tier now 0.4847
against 417.97 pre-fix; vapour_pressure 0.9744 against 156.58). Every delivered
figure is post-fix.

**Deliverable:** `ROUND25_FINAL_REPORT.md` (689 lines) in `rebuilds\`, alongside
`REPORT.md` / `OPERA_REBUILD.md` / `GNN_REPORT.md`. Structure: short answer,
then stages 1–6 (published reproduction → classical DFT ablation → OPERA rebuild
→ full round-25 GNN campaign incl. transfer arms and perfeat → campaign status →
my independent open-source tier), then the published-benchmark question, eight
recommendations, an explicit "what this report does not establish", and a file
index.

### Final numbers added this entry

My tier, post-fix, fluorinated tier — GNN best wins **11/13**, median −7.3%; but
plain `gnn` wins only **6/13** (median +0.6%), so about half the GNN's margin
over a strong independent classical baseline comes from the transfer arms rather
than the architecture. My tier is level with or better than Nate's classical
tier-C on 11/13, which is what makes the GNN's margin meaningful rather than a
strawman victory.

Where my tier wins: **vapour pressure** (fluorinated 1.0526 vs GNN 1.1760,
+11.7%; all 0.9123 vs 1.0261, +12.5%), **acute oral LD50 all tier** (0.5383 vs
GNN 0.5474 and classical 0.5693 — best of the three, and 7.5% better than the
pipeline's 0.582, though still short of CATMoS's 0.47), and ppb_rat as a tie.

Against the published OPERA figures on their own shipped splits:

| endpoint | published | Nate repro | mine | GNN best |
|---|---|---|---|---|
| boiling_point | 22.08 | 21.45 | 16.011 | **13.455** |
| melting_point | 52.27 | 44.84 | 41.842 | **41.231** |
| water_solubility | 0.86 | 0.815 | 0.7254 | **0.6970** |
| vapour_pressure | 1.0 | 1.016 | **0.9123** | 1.0261 |

My open-source tier clears the published figure on all four (27/20/16/9%); the
GNN clears it on three of four and loses vapour pressure.

### Delivery note

`ROUND25_FINAL_REPORT.md` could not be attached to the chat: `device_stage_files`
requires a folder grant for `C:\Users\nateb\Documents\...` that this session does
not hold, and requesting one shows Nate an approval prompt, which was not worth
waking him for. Desktop Commander has read/write access, which is why the file
could be written. **I deliberately did not hand-copy the 689 lines into a second
file to attach** — a transcribed duplicate of a numbers-heavy report risks
silently diverging from the authoritative copy. The report is in `rebuilds\`
where the other reports live. If he wants it attached, one folder grant fixes it.

### Constraints held all night

ComfyUI untouched. `gpu_watchdog.ps1` unedited despite the `UTIL_LIMIT` fault
costing roughly half the wall clock — flagged in the report, not fixed, because
the authorisation I had covered resuming suspended jobs, not editing the script.
The campaign was never disturbed; all my work ran CPU-only and stayed inside
`rebuilds\claude_overnight\` plus the two files I was told I could write and the
new report.

## 2026-12-03 09:30 — live chat with Nate; report found already complete

Nate asked to see my own models and the DFT-feature results. Read only; the only
write was re-running `claude_overnight\consolidate.py` (read-only over
`results\`, writes only inside `claude_overnight\`) to regenerate
`PERFEAT_SUMMARY.csv` and `PLATFORM_COMPARISON.csv` against the post-fix
`CLAUDE_ALL.csv`.

### Correction to the 06:49 entry and to what I told Nate at 09:17

I reported stage 6 and the recommendations as outstanding. **They are not.**
`ROUND25_FINAL_REPORT.md` was last modified **07:36:38** and is complete: stages
1–5, stage 6, the published-benchmark section, 8 recommendations, a
"does not establish" section and a file manifest — 711 lines, 39,156 bytes.
`claude_overnight\results\CLAUDE_ALL.csv` finished at 07:03 (348 rows, all 13
modelled endpoints post-fix) and `PERFEAT_SUMMARY.csv` /
`PLATFORM_COMPARISON.csv` were regenerated at 07:32.

**Cause of the error: the 07:03–07:36 work was never appended to this log.** The
06:49 entry was accurate when written; an autonomous session then finished the
report and exited without logging it, so the next reader (me) reported stale
state from the log as instructed. Nothing is wrong with the outputs — only with
this log's coverage of them. Flagging it because the whole point of the append
rule is that the log is the state of record.

### Verification performed this run

Re-ran `consolidate.py` and checked its output against the tables already in the
report. They match exactly, including `acute_oral_ld50` fluorinated (mine 0.6364
blend vs `gnn+pre(bde)` 0.5970, −6.2%) and the post-fix blends on
`fraction_unbound` (0.4847 all) and `vapour_pressure` (0.9744 all) that had been
417.97 and 156.58 before the clipping fix. No stale pre-fix figure survives in
the report. Who-wins summary confirmed: fluorinated GNN best 11/13 median −7.3%,
plain `gnn` 6/13 median +0.6%.

### Nothing running, nothing queued

`status.py` 22/22, chain 3/3, RUNNING NOW: nothing. `best_models.py` PID 21920
exited after writing `CLAUDE_ALL.csv` at 07:03. No watchdog instance running
(correct with an empty queue); GPU 2814 MiB / 0% at 06:49. `gpu_watchdog.ps1`
still unedited and still carrying the two faults in recommendation 8.

## 2026-12-03 09:37 — WATCHDOG FIXED (authorised live by Nate)

Nate instructed: fix the watchdog, ComfyUI is coming back up. **The read-only
constraint was overridden by him live for this change.** It still stands for
scheduled progress runs.

### Root cause — not what recommendation 8 guessed, and provable

`nvidia-smi --query-compute-apps=pid,process_name,used_memory` returns
**`[N/A]` for every row on this card** — a GeForce RTX 5080 under the Windows
WDDM driver model cannot report per-process GPU memory. The old script built
`$others = memory.used - $myVram`, accumulating `$myVram` behind
`if ($v -match '^\d+$')`. That guard never matched, so `$myVram` was
permanently **0** and `$others` was **the whole device total, our own training
job included**. Both triggers were therefore comparing our own GPU usage
against a "someone else is using the GPU" threshold.

That one bug explains both overnight symptoms exactly:
- "others using 7708 MB, util 3%" with nothing else on the card — that was our
  own trainer (~5 GB) plus ~2.4 GB of desktop apps.
- The 15–30 s flapping on `UTIL_LIMIT = 55` — device-wide utilisation is ~57%
  while we train and ~2% the instant we suspend, so it oscillated by
  construction.

**Second, independent fault found while reading the source:** `$pats` listed
the launchers but not `gnn_run.py` or `gnn_summary.py`, both of which hold
CUDA (`probe_routes.py` imports `gnn_run` in-process; `chain.py` and
`queue_pk.py` spawn `run_all_gnn.py` → workers). Unlisted workers were never
suspended, so on some jobs the watchdog achieved nothing while logging that it
had suspended training.

### Changes made to `gpu_watchdog.ps1`

Original preserved as `gpu_watchdog.ps1.bak-2026-12-03` (3742 bytes).

- **Suspend on device total only**, `SUSPEND_TOTAL_MB = 11500`. Derived from the
  measured states in this very log: training + desktop 7.7–8.1 GB, training +
  Comfy resting ~9.2 GB, training + active generation 13.9–15.6 GB.
- **Utilisation can no longer trigger a suspend.** It is consulted only as a
  resume guard (`RESUME_UTIL = 25`), where it is valid because our own
  utilisation is ~0 while suspended. This removes the flapping class of bug.
- `RESUME_TOTAL_MB = 9500` with `RESUME_CONFIRM = 2` consecutive calm polls, so
  it will not resume into the gap between two queued generations.
- **"Ours" is now the process tree:** seed PIDs matched from an extended `$pats`
  (now including `gnn_run.py`, `gnn_summary.py`, `best_models.py`) plus every
  descendant via `ParentProcessId`, so future workers are covered without
  editing the list. Suspend and resume act on the whole set.
- Heartbeat line logs raw readings every ~40 polls (~10 min).
- New parameters `-DryRun -Seconds -SuspendMB -ResumeMB -ResumeUtil`. The bare
  invocation Nate uses is unchanged and still correct:
  `powershell.exe -ExecutionPolicy Bypass -WindowStyle Hidden -File ...\gpu_watchdog.ps1`

### Verification performed

1. `-DryRun` with nothing training: 8 polls, total 2650–2672 MB, util 0%,
   `my procs 0`, verdict "would leave running". Correct.
2. `-DryRun` with a dummy parent python (PID 32044) that spawns a child
   (39856): `my procs 2`. **The descendant walk works — this is precisely what
   the old name-matching missed.**
3. Forced `-SuspendMB 1000 -ResumeMB 99999 -ResumeUtil 99 -Seconds 2` against a
   second dummy pair (38476 / 32004): logged alternating
   `SUSPENDED ... 2 procs` / `resumed ... calm for 2 polls, 2 procs`, so both
   transitions work on a process tree. The dummies then **ran to completion on
   their own**, confirming they were left resumed, not frozen.
4. Watchdog test instance stopped; dummy processes gone; `_wd_test.py` and
   `_wd_cleanup.ps1` removed from `claude_overnight\`.

The 09:34–09:37 lines in `_watchdog.log` are from these tests with a forced
1000 MB threshold. A `NOTE:` line has been appended to `_watchdog.log` saying
so, so a future reader does not mistake them for real GPU events. Earlier log
content was not altered.

**Not started.** With an empty queue the watchdog exits immediately by design
("no jobs left"). It will be started alongside the next training run.

### Known limitation, recorded deliberately

A generation that stays under roughly 3 GB will not be caught, because the
suspend threshold has to sit above our own training footprint. Lowering it
re-creates the original bug. The correct upgrade, if that case matters, is a
rolling-baseline rule (suspend when the device total exceeds its own running
minimum by >5 GB), not a lower fixed limit. Recommendation 8 in
`ROUND25_FINAL_REPORT.md` has been rewritten with the confirmed root cause, the
fix, the test evidence and this limitation.

ComfyUI untouched throughout; it is currently resting on the card (PID 3140,
~2.65 GB, util 0%).

## 2026-12-03 09:49 — scheduled progress run

### Nothing new since the 09:37 entry

`status.py` 09:49: campaign 22/22 ok, chain 3/3 ok, queue 22/22 done, next up
none, **RUNNING NOW: nothing**. Result-file counts unchanged from the
campaign-complete state: noise 6, nodebde 7, curve 2, perfeat 7, arm matrix 14,
transfer arms 84. Headline unchanged (per-bond vs aggregated BDE: all median
−1.8% helps 10/14; fluorinated −2.5% helps 10/14; run>=4 PFAS −5.1% helps 5/7,
n tiny).

`results\_campaign.json` last changed **04:55:23** — before the 04:59
campaign-complete entry — so no route has finished since the last report. No
CSVs read this run: every route the status listing shows is already covered by
the 00:48 / 01:46 / 02:05 / 03:18 / 04:16 / 04:59 entries. Nothing failed.
Newest file in `results\` is `_watchdog.log` (09:37:48), i.e. the test lines
from the fix already logged.

### Watchdog — resume exception NOT exercised, and its description is stale

No training processes exist, suspended or otherwise, so there was nothing to
resume. Recording for the next scheduled run: **this run's prompt still
describes the pre-09:37 watchdog** (`VRAM_LIMIT_MB = 6500` vs an old 4500, and
PIDs 31156 / 8244 as a stale test harness). After the 09:37 rewrite the script
uses `SUSPEND_TOTAL_MB = 11500` / `RESUME_TOTAL_MB = 9500` / `RESUME_UTIL = 25`
on the device total over our whole process tree, and those PIDs are long gone.
A future run finding a suspension should check against the 09:37 entry, not the
prompt's figures, and should treat the mismatch as "does not match the
description" unless the prompt has been updated.

Read-only held: the only write this run was this log entry.

## 2026-12-03 09:50 — documentation audit + 15 per-endpoint notebooks

Nate's gate: nothing moves on to new modelling until everything is written down
and every endpoint has a notebook containing all its models with explanations.
This entry closes that gate. Authorised live; the read-only constraint remains
in force for scheduled progress runs.

### Coverage audit (`claude_overnight\audit_docs.py`, new)

Walks `results\` and `claude_overnight\results\` and checks each file against
the six documents. 337 files scanned. Most of the "uncovered" hits are per-arm
raw files (`*_gnn_pre*.csv`, `*_preds.npz`, `*_summary.json`, `_log_*.txt`) that
were aggregated into `GNN_ALL.csv` and are discussed collectively — my audit's
test was too literal and that is a limitation of the audit, not a documentation
gap. Two genuine gaps did fall out, both now written up as **stage 7** of
`ROUND25_FINAL_REPORT.md`.

### Gap 1 — the arms fail on the SAME compounds (new evidence)

`*_preds.npz` holds per-compound predictions and SMILES for every arm, which no
summary CSV does. Mean off-diagonal correlation of |error| between arms:

hlm 0.816 · mdr1 0.839 · rlm 0.862 · ppb_human 0.871 · ld50 0.882 · MP 0.916 ·
FU 0.927 · BP 0.931 · WS 0.934 · solubility_ph68 0.936 · ppb_rat 0.949 ·
thyroid 0.962 · VP 0.971 · RE 0.978. **Mean 0.912 across 14 endpoints; no pair
anywhere below 0.765.**

If BDE/DFT carried information the graph lacked, the arms receiving it should
fail on a different subset of molecules. They do not — same compounds, nearly
the same amounts. **This is the strongest form of the campaign's central
finding because it needs no noise floor.** It is also internally consistent:
correlation is highest exactly where plain `gnn` wins (RE, VP) and lowest on the
PK/ADME endpoints where pretraining delivers real gains (hlm, mdr1, rlm).

### Gap 2 — `PFAS_CLEAN_RESCORE.csv` was cited in NO document

It rescores the PFAS cells as `PFAS all` and `PFAS out-of-sample` (compounds
remaining after removing those present in the surrogate models' own training
data). Out-of-sample counts: BP 15→**13**, RE 10→**4**, thyroid 7→**3**,
MP 5→**4**, VP 4→**1**, FU 3→**0**, WS 0→0.

**This makes recommendation 5 stronger than it was written.** On a clean basis
four of seven endpoints retain 0, 1, 3 and 4 compounds; vapour pressure and
fraction unbound have effectively no independent PFAS evaluation at all. Arm
ordering on the clean BP cell (n=13) is gnn+bde 16.77 < gnn 17.79 < gnn+bde+dft
20.81 < gnn+bdescalars 21.42 < gnn+dft 21.77 — same direction as n=15, still
n=13, changes nothing, recorded so it is not re-derived.

### The notebooks (`claude_overnight\notebooks\`, new)

`build_notebooks.py` generates and executes one notebook per endpoint. **15
notebooks, 33 cells each, 8–12 embedded plots each, all executed cleanly, zero
errors, 7.3 MB total.** Sections per notebook: the tiers and split · DFT
applicability-domain coverage for that test set · classical tiers A/B/C · OPERA
rebuild + published figure · classical DFT ablation · all 14 GNN arms · transfer
arms with frozen-vs-unfrozen · the four probe routes with readings · my
open-source tier with blend weights · head-to-head best-per-class · residual
analysis from `*_preds.npz` including worst-10 compounds by |error| and the
error-correlation matrix · a written verdict.

They re-read the result files rather than re-fitting, so they cannot drift from
the report. `atmospheric_oh_rate` gets one too, documenting the untested
endpoint. 69 `[absent]` notes across all notebooks, each one a route genuinely
not run for that endpoint, stated as such rather than left blank.

Two bugs found and fixed while building: the OPERA-DFT CSVs use a different
schema (`test,config,subset,n,rmse`, no `model`/`r2`) which crashed the two
endpoints that have those files; and `matplotlib.use("Agg")` silently produced
notebooks with zero plots under nbconvert — switched to `%matplotlib inline`.
Both fixed and re-executed; the 15/15 clean run is post-fix.

### Report changes

- New **stage 7** section with gaps 1 and 2 above.
- **Recommendation 8 rewritten** earlier this session with the confirmed
  watchdog root cause, the fix and its tested limitation.
- Files manifest updated with the notebooks, `build_notebooks.py`,
  `audit_docs.py` and the watchdog backup.

Temporary scripts removed (`_probe_schemas.py`, `_check_nb.py`,
`_new_findings.py`, `_wd_test.py`, `_wd_cleanup.ps1`).

### State

Campaign 22/22, chain 3/3, nothing running, nothing queued, nothing failed.
GPU idle apart from ComfyUI resting (~2.65 GB, util 0%). Watchdog not running
(correct with an empty queue). **Nate's gate is now closed: documentation and
notebooks complete, so the next piece of work is the best-possible-model push.**

---

## 2026-12-03 14:50 � Baseline comparability work begins (Nate live)

New remit from Nate: get the existing best models into a state where new models
can fairly be compared against them. Report published models as their authors
did, then report what they actually are once leakage is removed, and do the same
for every model we have built. Then attack each endpoint.

### Scheduled task removed

`PFAS round 25 progress` (trig_019AChBQcLBgzjGrkXmhheFP, 3-hourly at :48) was
deleted at Nate's instruction. The campaign is complete, so it had nothing left
to report, and its prompt had gone stale � it still described the pre-rewrite
watchdog and named PIDs 31156/8244 as a stale test harness.

### Three diagnostics, all three answered

1. **The ld50 test-set gap (2019 vs 2174) is leakage, not featurisation.**
   142 distinct SMILES / 155 records appear in CATMoS's own training set.
   Graph featurisation drops exactly zero molecules from that test set.
2. **Per-seed scores cannot be recovered from what is on disk.** The arm matrix
   did run 3-5 seeds per endpoint (`run_all_gnn.py` ORDER), but `gnn_run.py:225`
   averages the seed predictions into one ensemble vector before scoring, and
   `*_preds.npz` stores only that mean. There is no spread to recover. Error
   bars require a re-run that scores each seed before averaging.
3. **Only the GNN saved per-compound predictions** (98 `*_preds.npz`). The
   classical tiers, the OPERA rebuild and the independent `claude_*` tier wrote
   summary CSVs only, so none of them can be rescored on a corrected test set
   without refitting. Independent tier refit cost is ~7,428 s total, CPU only,
   so it does not compete with ComfyUI for the card.

### Split protocol settled from the published literature

Nate's objection � that a Tanimoto split would lump PFAS families together and
stop any real learning � is correct in spirit but aimed at the wrong target.

- **Murcko scaffold splitting is the method that actually degenerates.** 89% of
  PFAS in PFASSTRUCT V6 are linear perfluoroalkyl chains with no ring system, so
  their scaffold is the empty string; in one 209-compound benchmark 187 (89.5%)
  had an empty scaffold and the other 22 spanned 15 scaffolds.
- **Butina clustering does not collapse the chemistry.** In that same benchmark
  209 compounds formed 108 Butina clusters, mostly singletons, and cutoffs of
  0.5/0.6/0.7/0.8 left the partition essentially unchanged.
- **Leave-one-subclass-out is what the field calls most rigorous**, and it is
  this platform's actual question: it simulates a new replacement chemistry
  entering commerce. A 2026 PFAS groundwater-mobility model used it over PFCA,
  PFSA, PFECA, FTOH, FTS, FOSA and treated MAE as primary because R2 is
  normalised by each held-out set's variance.
- **Split type changes which model family wins.** Under leave-overlap-out a
  transformer+Ridge held Spearman 0.75 vs 0.79 under 5-fold CV, while
  Morgan-FP RF and XGBoost fell from 0.52/0.59 to 0.32/0.33. Our independent
  tier is fingerprint/descriptor based and may be flattered by easy splits.
- **Repeat the partition, not just the seed.** Macro AUROC over five regenerated
  partitions was 0.751 +/- 0.014, about 7x smaller than the within-partition
  fold spread of +/-0.10.

Agreed plan: three tracks for every model � shipped split (as published, and
leak-free), Butina cluster-out 5-fold x 5 partition seeds (ECFP4 2048, cutoff
0.6, with a 0.5/0.7/0.8 sensitivity check), and leave-one-family-out by head
group. Plus an applicability domain (mean top-5 ECFP4 Tanimoto, outside beyond
0.3-0.4) and Y-randomisation as a null.

### Leakage census complete � and the leakage is mostly NOT there

`baseline/leakage_census.py` written and run. Outputs
`baseline/LEAKAGE_CENSUS.csv` and `baseline/TESTSET_MANIFEST.json` (the frozen
per-endpoint test-set record: every test molecule with exact / canonical /
InChIKey leak flags). No modelling; structures only.

| endpoint | n_test | leaked (InChIKey) | % | clean n | clean fluorinated |
|---|---|---|---|---|---|
| acute_oral_ld50 | 2174 | **189** | **8.69** | 1985 | 139 |
| ppb_rat | 177 | 5 | 2.82 | 172 | 48 |
| melting_point | 2166 | 19 | 0.88 | 2147 | 149 |
| water_solubility | 1067 | 9 | 0.84 | 1058 | 53 |
| ppb_human | 362 | 3 | 0.83 | 359 | 112 |
| mdr1_efflux | 529 | 1 | 0.19 | 528 | 97 |
| boiling_point | 1358 | 0 | 0 | 1358 | 115 |
| vapour_pressure | 679 | 0 | 0 | 679 | 50 |
| fraction_unbound | 807 | 0 | 0 | 807 | 151 |
| hlm_clearance | 618 | 0 | 0 | 618 | 113 |
| rlm_clearance | 611 | 0 | 0 | 611 | 113 |
| solubility_ph68 | 435 | 0 | 0 | 435 | 68 |
| thyroid_in_vitro | 10 | 0 | 0 | 10 | 10 |
| radiative_efficiency | 121 | 0 | 0 | 121 | 52 |

**Eight of fourteen endpoints have zero train/test overlap by any of the three
criteria.** Five more leak under 3%. Only `acute_oral_ld50` is materially
compromised, and there the stricter criteria catch more than exact matching
does (155 exact -> 186 canonical -> 189 InChIKey), meaning some molecules are
written differently on each side of the split. The GNN's own filter was the
loose one, so moving to InChIKey removes 34 more than it did.

`atmospheric_oh_rate` skipped as always: the Zenodo Vreact deposit is still
unauthorised.

**This revises the earlier expectation that leak correction would move the
numbers.** It will not, except on ld50. The real comparability gaps are the
missing error bars and the absence of any structure-supervised split, not
leakage.

### State

Nothing running, nothing queued, nothing on the GPU but ComfyUI resting.
Next: the scoring change so every model predicts the FULL shipped test set and
the filter is applied at scoring time, giving both numbers from one fit.
No code outside `baseline/` has been modified.

---

## 2026-12-03 15:10 � Baseline re-run launched, running unattended

Nate handed the session over for ~5 hours. Scoping decision taken and stated to
him: **do the published-split baseline properly first** (per-seed error bars +
dual leak scoring), and leave the Butina / family tracks for a second campaign.
Butina at 5 folds x 5 partitions is 25 fits per arm per endpoint, which does not
fit in the window alongside everything else. Error bars on the published split
are what actually make the existing models comparable, which was the task.

### New code, all reviewable, nothing existing rewritten

- `baseline/leakage_census.py` � the duplicate census (run, see previous entry).
- `baseline/split_feasibility.py` � which endpoints can support a family
  holdout, and the Butina cluster structure. Run; results below.
- `lib/protocol.py` � the evaluation protocol. Owns identity (exact /
  canonical / InChIKey), Butina clustering and fold assignment, head-group
  classification, applicability domain, dual-track scoring, and seed/fold
  aggregation with standard deviations. **New file; nothing imports it except
  the new code.**
- `baseline/run_baseline.py` � the re-run. Scores each seed separately AND the
  ensemble, predicts the FULL test set so the duplicate filter applies at
  scoring time, saves per-seed predictions plus leak flag, domain similarity
  and family per test molecule.
- `baseline/queue_baseline.py` � all 13 endpoints, smallest first, resumable.
- `baseline/build_table.py` � assembles `BASELINE_TABLE.csv` / `.md`.
- `baseline/finish_baseline.py` � waits for the queue, builds the table,
  rebuilds the notebooks, appends its own completion section to this log.

`gnn_run.py` was deliberately NOT modified, so the completed campaign stays
reproducible. `run_baseline.py` imports its helpers and runs its own loop.

### Two edits to existing files

1. `gpu_watchdog.ps1` � added `queue_baseline.py` and `run_baseline.py` to
   `$pats`. Without them the watchdog started, recognised no jobs and exited
   immediately, which would have left the training fighting ComfyUI for the
   card. Nothing else in that file touched; thresholds unchanged.
2. `lib/make_notebook.py` � added **Section E, the comparable baseline**, and
   fixed 7 literal `\u2014` escapes that were rendering as text in the Section D
   and E headings. Section E's training call is gated behind
   `RUN_IF_MISSING = False` so batch-executing the notebooks can never silently
   start a GPU run.

### Structural findings from split_feasibility.py

**Butina does not collapse this chemistry** � the empirical answer to Nate's
objection, on his own data. Largest cluster holds 0.3-4.0% of compounds on
every endpoint except thyroid:

| endpoint | molecules | clusters | singletons | largest |
|---|---|---|---|---|
| boiling_point (F only) | 470 | 321 | 261 | 19 (4.0%) |
| melting_point (F only) | 627 | 430 | 343 | 17 (2.7%) |
| vapour_pressure | 2819 | 1816 | 1469 | 101 (3.6%) |
| acute_oral_ld50 (F only) | 560 | 365 | 289 | 20 (3.6%) |
| hlm / rlm / mdr1 / solubility_ph68 | 2173-3087 | 1977-2792 | 1822-2564 | 8-9 (0.3%) |
| radiative_efficiency | 445 | 362 | 324 | 13 (2.9%) |
| **thyroid_in_vitro** | **39** | **14** | 8 | **16 (41%)** |

Thyroid cannot take a cluster-out split. It needs its published one.

**Family holdouts are thinner than hoped.** Named PFAS subclasses with >=8 held
and >=60 remaining: boiling_point (PFCA 10, PFECA 11), melting_point (FTS 16,
PFCA 20), acute_oral_ld50 (FTS 19, PFCA 10), water_solubility (PFCA 15),
vapour_pressure (PFCA 10). Eight cells, mostly PFCA. Every other endpoint has
only the `fluorinated_other` catch-all. So a third holdout was added that IS
available everywhere and is arguably the platform's hardest question:
**hold out all fluorinated compounds** (116-587 per endpoint) and train on
non-fluorinated chemistry only.

The head-group classifier is checked against ten known structures � PFOA, PFOS,
PFBS, GenX/HFPO-DA, ADONA, 6:2 FTS, 8:2 FTOH, FOSA, fluorobenzene, benzene � and
gets all ten right. One pattern was wrong on first write: PFECA demanded CF2 on
both sides of the ether, which misses GenX, whose ether carbon carries a single
fluorine. Fixed and re-tested.

### First results, and they already bite

| endpoint | n | best arm | leak-free RMSE | control `gnn` | clears the spread? |
|---|---|---|---|---|---|
| ppb_rat | 48 | gnn+bde+pre(bde) | 0.4712 +/- 0.0270 | 0.5251 +/- 0.0282 | **yes** |
| radiative_efficiency | 52 | gnn+bdescalars | 0.0996 +/- 0.0055 | 0.1018 +/- 0.0045 | **no** |

`radiative_efficiency` is the warning. The completed campaign reported
`gnn+bdescalars` as its winner on that endpoint. With seed spread attached, the
2.2% margin is inside the noise and the claim does not survive. Expect more of
these.

### Thyroid: the published split is NOT derivable from what is on disk

`Evangelista_hTTR_PFAS_zenodo.xlsx` holds three sheets � Dataset, References,
Acronyms. The PCA scores that define the published 'by structure' split are in
Table S5 of the paper's SI, which is not in the Zenodo deposit. Implementing
that split needs a download, which is Nate's to authorise. Thyroid therefore
keeps its random 75/25 split and its numbers should not be quoted: n=10 test.

### Running now

- `queue_baseline.py` (detached) � 13 endpoints, smallest first.
- `finish_baseline.py` (detached) � waits, then builds the table and notebooks.
- `gpu_watchdog.ps1` PID 30248, started 14:59:41, thresholds unchanged
  (suspend >11500 MB device total; utilisation never triggers a suspend).

Note for a future session: PIDs 31156 and 8244 are still a **stale test harness**
from 2026-12-02 11:50, not watchdogs. Their command lines contain
`Start-Job ... Start-Sleep -Seconds 50 ... test-window-over`. Left alone
deliberately. A genuine watchdog matches
`-ExecutionPolicy Bypass -File ...gpu_watchdog.ps1` with no `Start-Job`.

---

## 2026-12-03 17:52 - baseline re-run finished (unattended)

Launched by the 2026-12-03 afternoon session while Nate was away.

### Endpoints scored

| endpoint | ok | seconds |
|---|---|---|
| radiative_efficiency | yes | 73.0 |
| ppb_rat | yes | 77.4 |
| ppb_human | yes | 1088.4 |
| solubility_ph68 | yes | 258.7 |
| mdr1_efflux | yes | 282.7 |
| vapour_pressure | yes | 509.7 |
| rlm_clearance | yes | 528.4 |
| hlm_clearance | yes | 456.8 |
| fraction_unbound | yes | 522.8 |
| water_solubility | yes | 395.8 |
| boiling_point | yes | 2212.9 |
| melting_point | yes | 1804.6 |
| acute_oral_ld50 | yes | 2229.4 |

13 succeeded, 0 failed.

### Artefacts

- `baseline/BASELINE_TABLE.csv` / `.md` - the comparable table
- `baseline/results/<key>_baseline.csv` - every seed, both tracks, three tiers
- `baseline/results/<key>_baseline_preds.npz` - per-seed predictions over the
  FULL test set, plus the leak flag, applicability-domain similarity and
  head-group family for every test molecule
- `baseline/LEAKAGE_CENSUS.csv`, `baseline/TESTSET_MANIFEST.json` - the frozen
  test-set record every scoring step now reads
- `baseline/SPLIT_FEASIBILITY.csv`, `baseline/BUTINA_SUMMARY.csv` - which
  endpoints can support a family holdout, and the cluster structure
- notebooks rebuilt with **Section E - the comparable baseline**

### What is NOT done

- The Butina cluster-out and leave-one-family-out tracks. `lib/protocol.py`
  implements both and `baseline/SPLIT_FEASIBILITY.csv` says where they are
  usable, but no model has been fitted under them yet. That is the next
  campaign, and it is where the DFT features have their real test.
- The classical and independent (`claude_*`) tiers still have no saved
  per-compound predictions, so they are not in the dual-scored table. They
  need a refit, about 7,400 s of CPU, which does not touch the GPU.
- `thyroid_in_vitro` keeps a random 75/25 split. Its published split is a
  PCA-ranked 'by structure' procedure whose scores are in Table S5 of the
  paper's SI, which is NOT in the Zenodo deposit on disk. Downloading that
  is Nate's to authorise. Until then its numbers mean little: n=10 test.
- `atmospheric_oh_rate` still never run; the Zenodo Vreact deposit remains
  unauthorised.

---

## 2026-12-03 20:55 � Baseline complete; table and notebooks rebuilt

### All 14 endpoints scored, both model families, on identical test rows

`baseline/BASELINE_TABLE.csv` / `.md` (35 rows) now carries, per endpoint per
tier: best arm, which family it came from, per-seed mean and sd, the ensemble
number, the as-shipped and leak-free tracks, the published figure, and two
conservative verdict columns.

### Thyroid: the published split was recovered

Nate downloaded the MDPI supplementary zip. **Table S2 of Supplementary
Materials S1 carries the authors' own train/test assignment** � Status =
Training 43 / Test 20 / Excluded 5, exactly the paper's stated split � plus
SMILES, the target (Log RP), the three descriptors the published MLR uses
(piPC5, GGI9, AATSC0e) and the HAT leverage thresholds (h*=0.2791 and 0.1905).
Table S5 is PCA score *plots*, not a numeric table, so the earlier note in
`lib/endpoints.py` was wrong about where the split lives.

`baseline/make_thyroid_split.py` recovers it to `baseline/thyroid_published.csv`
and `run_baseline.shipped_split` now prefers it for that endpoint. Effects:
test set 10 -> **20**, usable dataset 39 -> **63**, no structure in both halves,
and the comparison against their reported R2 0.81 is now like-for-like.

### THE HEADLINE: most of the apparent GNN advantage does not survive

With both families scored on the same rows AND seed spread attached, the best
arm clears the control's spread on only **5 of 14** endpoints � and on four of
those five the winner is the **independent tier**, not the GNN:

| endpoint | n | best arm | family | leak-free RMSE | control `gnn` | clears spread |
|---|---|---|---|---|---|---|
| vapour_pressure | 50 | claude_xgb | independent | 1.0437 | 1.2299 +/- 0.0496 | yes |
| ppb_rat | 48 | claude_blend | independent | 0.4249 | 0.5251 +/- 0.0282 | yes |
| mdr1_efflux | 97 | claude_xgb | independent | 0.4628 | 0.5069 +/- 0.0305 | yes |
| acute_oral_ld50 | 139 | claude_blend | independent | 0.6483 | 0.6987 +/- 0.0258 | yes |
| solubility_ph68 | 68 | gnn+pre(bde) | GNN | 0.5931 +/- 0.0195 | 0.6767 +/- 0.0277 | yes |
| boiling_point | 115 | gnn+bde | GNN | 14.7030 +/- 1.1753 | 15.0849 +/- 0.5253 | no |
| melting_point | 149 | claude_xgb | independent | 38.9851 | 39.5940 +/- 1.2840 | no |
| water_solubility | 53 | claude_xgb | independent | 0.8803 | 0.9240 +/- 0.0853 | no |
| fraction_unbound | 151 | claude_blend | independent | 0.4735 | 0.4873 +/- 0.0161 | no |
| hlm_clearance | 113 | gnn+pre(patents) | GNN | 0.4865 +/- 0.0089 | 0.5094 +/- 0.0280 | no |
| rlm_clearance | 113 | gnn+bde | GNN | 0.4750 +/- 0.0120 | 0.4824 +/- 0.0330 | no |
| ppb_human | 112 | claude_blend | independent | 0.4180 | 0.4318 +/- 0.0226 | no |
| thyroid_in_vitro | 20 | gnn+bde+pre(patents,frozen) | GNN | 0.5742 +/- 0.0316 | 0.5922 +/- 0.0562 | no |
| radiative_efficiency | 52 | gnn+bdescalars | GNN | 0.0996 +/- 0.0055 | 0.1018 +/- 0.0045 | no |

The earlier campaign had the GNN winning 11 of 14 on the fluorinated tier. Two
corrections account for the change: the independent tier is now scored on the
same rows (it previously scored duplicates the GNN had dropped), and seed spread
is attached, which dissolves most of the small margins. `radiative_efficiency`
is the clearest casualty � `gnn+bdescalars` was reported as its winner and its
2.2% margin is inside the noise.

**IMPORTANT ASYMMETRY, do not over-read the table.** The independent tier is a
single fit at seed 0, so its rows are point estimates with no sd, while the GNN
rows are means over 3-5 seeds. `beats_control` compares a tier point estimate
against only the control's sd, which biases that column toward "yes" for the
tier. Running the tier at several seeds is the fix and has not been done.

### Published figures, like-for-like

Comparison uses the ENSEMBLE on the as-shipped track, since a published number
was measured by one deliverable model on the authors' whole test set. The
per-seed mean understates the model � boiling point is 14.70 per-seed against
13.51 as an ensemble � so an earlier version of this table was unfair to us.

| endpoint | ours (ensemble, as shipped) | published | beats |
|---|---|---|---|
| boiling_point | 13.5121 | 22.08 | **yes** |
| melting_point | 41.2 (tier best; no ensemble row) | 52.27 | yes |
| vapour_pressure | tier best | 1.00 | yes |
| water_solubility | tier best | 0.86 | yes |
| acute_oral_ld50 | � | 0.47 | no |
| radiative_efficiency | 0.0660 | 0.05 | no |

### A mistake worth recording

Section E was first added to `lib/make_notebook.py`, which is NOT the generator
that produces `claude_overnight/notebooks/`. That directory is built by
`claude_overnight/build_notebooks.py`, which has its own numbered sections 1-12
and an `--execute` flag. The finisher ran it without `--execute`, so the first
rebuild produced notebooks with no outputs and no baseline section at all.

Fixed: the baseline section is now **section 12** of
`claude_overnight/build_notebooks.py` (verdict renumbered to 13), and the
notebooks are being rebuilt WITH `--execute`. `lib/make_notebook.py` keeps its
Section E too; it is harmless and that generator writes elsewhere.

### Still open

- Butina cluster-out and leave-one-family-out: `lib/protocol.py` implements both,
  `baseline/SPLIT_FEASIBILITY.csv` says where they are usable, nothing fitted yet.
- Independent tier at multiple seeds, to remove the asymmetry above.
- `atmospheric_oh_rate` still unrun; Zenodo Vreact deposit unauthorised.
- Off-machine backup of `rebuilds\` still not done.

---

## 2026-12-03 21:00 � Deck built; three new tasks opened for tonight

### Meeting deck

`PFAS replacement screening � status and findings`, 12 slides, speaker notes on
every slide. Artifact: https://claude.ai/artifact/2KRnuU8wKyRpzogvEmk1rk

Arc: setup (platform goal, endpoint search, method) -> finding 1, the negative
result (features substitute for model capacity; four corroborating routes;
error correlation 0.912) -> finding 2, the positive (BDE as pretraining,
8-21% on six endpoints) -> the rigour work -> the two outcome slides (only
5/14 wins clear the noise and 4 of those 5 go to the classical tier; but 4 of 6
published figures beaten) -> limits -> four prioritised next moves.

Notebooks confirmed: 15 rebuilt, 40 cells each, executed with outputs, all 15
carrying the new **section 12, the comparable baseline**.

### Tonight's three tasks, as Nate set them

1. **GitHub**: update, organise, make it neat and ready to share with the collaborator.
   Also "all ML models (DFT ones) as accurate as possible".
2. **DFT database**: confirm we have the latest version; prepare a BDE version
   and a parent-PFAS version for the collaborator. The previous ones confused her.
3. **Carla meeting tomorrow**, needs: (a) the updated DFT ML models,
   (b) logKow/logKaw benchmarking results, (c) why the PM7 plan failed,
   (d) LD50 model results, (e) everything from the current campaign.

Scoping begins now; order and open decisions recorded in the next entry.

---

## 2026-12-03 21:20 � BDE model location collapsed onto the October model

### The bug

`BDE_ML_clean.ipynb` set `OUTPUT_DIR = Path("ML_Models")` � a RELATIVE path, where
every other model notebook uses an absolute
`MODEL_DIR = Path(r"C:\Users\nateb\Documents\ML\ML_Models")`. Run from inside
ML_Models, it wrote its four artefacts to **ML_Models\ML_Models\**. Three
generations of the BDE model were therefore on disk, two of them sharing filenames
at different depths:

| date | path | holdout MAE | R2 |
|---|---|---|---|
| 2026-06-09 | `xgboost_bde_model_parent_holdout.pkl` | 1.668 | 0.955 |
| 2026-08-15 | `ML_Models\xgboost_bde_model_optimized.pkl` | 1.357 | 0.960 |
| **2026-10-01** | `ML_Models\ML_Models\xgboost_bde_model_optimized.pkl` | **1.065** | **0.984** |

The October model: cv MAE 1.145 +/- 0.050, 10,444 dev rows, 1,809 holdout,
545 dev parents, 6,147 features, 120 Optuna trials, 5-fold GroupKFold grouped by
`Parent_SMILES` with a 15% parent-level holdout.

### Who was loading what

- `lib/graph_features.py` and `lib/pfas_dft_features.py` joined an extra
  `"ML_Models"` segment, so they loaded the **October** model. **The entire
  round-25 campaign used the correct model � no rework needed, and the per-bond
  BDE parquet caches under `cache/graphs/` stay valid.**
- `bde_predict_scalars.py` and `bde_probe.py` use `os.path.join(HERE, ...)`, so
  they silently used the **August** model (MAE 1.357). Anything run through those
  two was on the worse model.

### Fixed, by `ML_Models\fix_bde_model_location.py` (dry-run first, then applied)

1. June and August bundles **moved** to `ML_Models\_archive_pre_october_2026\`
   (archived, not deleted � recoverable).
2. The four October artefacts promoted into `ML_Models\`.
3. The extra `"ML_Models"` path segment removed from `graph_features.py` and
   `pfas_dft_features.py` (`.bak-prefix-fix` kept beside each).
4. `BDE_ML_clean.ipynb` `OUTPUT_DIR` set to the absolute path so a future run
   cannot recreate the nested directory.
5. The nested directory archived to `_archive_pre_october_2026\nested_ML_Models\`.

Verified: outer `model_metadata.json` reports holdout MAE 1.0646; both libraries
import; `per_bond_bde` on PFOA returns 24 scored bonds spanning 80.89 to 124.28
kcal/mol; `predict_bde_scalars` returns its 75 columns.

`App\*.py` uses `model_dir="ML_Models"` as a RELATIVE default resolved from
`Documents\ML` � that is correct and was deliberately left alone.

### Corrected model ranking, judged by MAE against where the data lives

Nate's point stands: the STRONG/USABLE verdicts in `model_analysis_summary.csv`
lean on R2, which is inflated by each property's spread. On MAE/IQR:

| model | MAE | R2 | IQR | MAE/IQR |
|---|---|---|---|---|
| **BDE** | 1.065 kcal/mol | 0.984 | 25.26 | **0.042** |
| homo_lumo_gap | 0.212 eV | 0.944 | 2.69 | 0.08 |
| logKaw | 0.569 | 0.948 | 5.40 | 0.11 |
| oxidation_potential | 0.206 V | 0.876 | 1.75 | 0.12 |
| logKow | 0.296 | 0.889 | 1.84 | 0.16 |
| dipole_moment | 1.21 D | 0.897 | 6.17 | **0.20** |
| reduction_potential | 0.273 V | 0.658 | 0.66 | **0.41** |

BDE is roughly twice as good as the next model on this basis. **dipole is NOT
strong** � its R2 0.897 rides on a 26 D p1-p99 range while its error is 20% of the
IQR. reduction is worst on both measures. A background agent is working on the
charge_class encoder-casing check, reduction tuning by repeated grouped holdout,
dipole overall, and a regenerated summary with scale-relative columns.

---

## 2026-12-03 21:25 � logKow / logKaw parity plots (Carla item 2)

Source: `partition_testing\benchmark_rows.csv` (91 matched rows from
`Experimental_benchmark_AUDIT.ipynb`; experimental value chosen by technique
quality, method_rank 1 best). Script: `partition_testing\parity_plots.py`.
Outputs: `parity_logKow_logKaw.png` (slide width 13.33 in) and
`parity_stats.csv`.

| property | subset | n | MAE | RMSE | bias | R2 vs parity | slope |
|---|---|---|---|---|---|---|---|
| logKow | strong acids excluded | 81 | 0.812 | 0.977 | -0.220 | 0.500 | **0.587** |
| logKaw | strong acids excluded | 8 | 0.558 | 0.803 | +0.390 | 0.693 | **1.157** |
| logKaw | ALL points | 10 | 1.577 | 2.638 | -0.819 | **-2.546** | 0.492 |

**logKow is compressed, not merely noisy.** Slope 0.587 against a parity line
means the DFT squeezes the real range toward the middle: high logKow
under-predicted, low over-predicted. MAE 0.81 on an experimental spread of about
6.5 log units. A single multiplicative correction would address the slope, which
is the case for a correction factor; a constant offset would not.

**logKaw is accurate but rests on 8 usable points.** Slope 1.157, MAE 0.56,
bias +0.39.

**The two strong acids decide the logKaw story.** 4:2 FTS and 6:2 FTS
(`strong_acid=True`) have errors of -6.16 and -5.15. Including them drives
logKaw R2 to **-2.55** � worse than predicting the mean. They are plotted as
open crosses and excluded from the fitted statistics, never dropped silently.
A neutral-species DFT calculation is the wrong comparison for a compound fully
ionised in water, which is the standing judgement call from the November audit
and is still open.

Note: the remembered "logKaw MAE about 0.35" corresponds to excluding 6:2 FTI as
well (a rank-3 Abusallout value, error +2.01). With it kept, MAE is 0.558.

---

## 2026-12-03 21:35 � Partition benchmark notebook; DFT provenance verified; a data bug

`partition_testing\Partition_Benchmark_Review.ipynb` (18 cells, executed).
Built by `build_partition_notebook.py`. Also writes `parity_by_smiles.csv`.

### VERIFIED: the right DFT data was grabbed

Every one of the 91 benchmark `dft` values was traced back to the raw
`data\MY_DFT_Partition_Coefficents.csv`. **All 91 match the NEUTRAL species.**
No point used an anion. This matters because experimental logKow for a
perfluoroalkyl acid is reported for the neutral species even though it is
essentially fully ionised in water.

### BUG FOUND: the `Charged` column is unreliable

A first pass flagged 8 points as having used an anion. They had not. The
`Charged` flag in `MY_DFT_Partition_Coefficents.csv` reflects **per-atom**
formal charges, so a nitro group `[N+](=O)[O-]` � charge separated per atom but
net neutral � sets it True.

| `Charged` | net -2 | net -1 | net 0 |
|---|---|---|---|
| False | 0 | 0 | 556 |
| True | 8 | 265 | **39** |

**39 of the 312 rows flagged `Charged=True` are net-neutral molecules.** Anything
that filters on that column is silently dropping good neutral data. The notebook
now recomputes net formal charge with `Chem.GetFormalCharge` and keys on that;
true split is 595 neutral / 273 anion, and no molecule appears as both.

### Experimental set provenance

81 logKow (70 Sangster at method_rank 2; 5 at rank 1; 6 at rank 3) and 10 logKaw
(7 at rank 1). Four literature sources: Endo2023_Kaw (21 values, primary),
Endo2023_desc (12, primary), KWR2024 (1, primary), Abusallout2022 (13,
**disputed**). Six rows had a tie between sources; max tie spread 0.12 log units,
so the reference values themselves are tight. COSMO_K_PFAS supplies 654 values
but all tier `computed` � correctly excluded from the experimental reference.

### COSMO-RS head to head, SAME molecules, strong acids excluded

| property | model | n | MAE | bias | R2 | slope |
|---|---|---|---|---|---|---|
| logKow | ours | 19 | **0.749** | -0.327 | 0.420 | 0.639 |
| logKow | COSMO-RS | 19 | 0.797 | +0.737 | 0.271 | **0.832** |
| logKaw | ours | 8 | **0.558** | +0.390 | **0.693** | 1.157 |
| logKaw | COSMO-RS | 8 | 0.704 | +0.488 | 0.621 | 0.940 |

Mixed, and worth stating honestly: we win on MAE for both properties, but
**COSMO-RS is closer on the typical molecule** (median abs error 0.48 against our
0.62; ours closer on 11 of 19) and **less compressed on logKow** (slope 0.832
against our 0.639). We beat it on the mean, it beats us in the middle of the
distribution. COSMO-RS also carries a large positive bias (+0.74) where ours is
mildly negative.

Our three worst logKow points are all around -2.0 to -2.3 log units and all
under-predictions: MeFBSA, a trifluoromethyl-isoxazole-carboxamide, and two
nitro-benzimidazoles.

---

## 2026-12-03 21:40 � Named per-molecule charts added (section 4b)

`Partition_Benchmark_Review.ipynb` now 21 cells, executed. New **section 4b**:
one row per molecule, sorted by the measured value, black bar = experiment,
teal dot = our DFT, purple square = COSMO-RS. Names on the axis rather than as
scatter labels, which at 27 points would be unreadable. Strong-acid flag moved
into the row label. Covers all 19 logKow and all 10 logKaw overlap molecules.

### The charts show something the summary statistics hide

**On the perfluoroalkyl carboxylic acid series, the two methods BRACKET the
experiment.** PFBA, PFPeA, PFHxA, PFHpA, PFOA, PFNA: our DFT sits consistently
BELOW the measurement, COSMO-RS consistently ABOVE it. Both errors are
systematic and they point in opposite directions along the homologous series.
Two consequences worth raising with Carla: the errors are not random, so a
correction is justified rather than merely curve-fitting; and the mean of the
two methods would beat either alone on this series.

**Perfluoroalkyl sulfonamides are our specific weak spot on logKow.** MeFBSA
(exp 3.51, ours 1.17, COSMO 3.88) and PFBSA (exp 2.85, ours 1.27, COSMO 3.09):
we are low by 1.6-2.3 log units where COSMO-RS is close. That is a head-group
failure, not a chain-length failure, and it is the largest non-strong-acid error
in the whole set.

**On logKaw the pattern reverses for the fluorotelomer alcohols** � ours is
closer on 6:2 FTOH and 4:2 FTOH, COSMO-RS closer on the sulfonamides (PFBSA,
PFHxSA, MeFBSA). 6:2 FTI is badly over-predicted by BOTH (exp -0.52, ours +1.49,
COSMO +1.55), which is a point worth checking: when two independent methods
agree with each other and disagree with the measurement by 2 log units, suspect
the measurement. Its source is Abusallout2022, the one tier marked **disputed**.

Everything is reproducible from `parity_by_smiles.csv`.


---

## 2026-12-03 - charge_class casing bug verified, reduction + dipole retuned, scaled summary

Background agent session. Every script is in `ML_Models\improve\` and is meant to be
stepped through in order; text/CSV/JSON output is in `ML_Models\improve\_out\`, the
cached feature matrices and Optuna sqlite files in `ML_Models\improve\_cache\`.
**No deployed model file was written or overwritten. Nothing was promoted.**

### 1. The charge_class casing bug IS fixed. Verified, not assumed.

Script: `improve\01_verify_charge_bug.py` -> `_out\01_charge_bug_verdict.txt`,
`_out\01_onehot_blocks.csv`, `_out\01_prediction_deltas.csv`.

Every encoder in `ML_Models` is fitted on `['Anionic', 'Neutral']` with
`handle_unknown='ignore'`, for all four electronic models. Both app-side feature
builders still derive the quantity in lowercase, but both now pass it through
`match_category()` before `transform()`:

* `src\property_utils.py` lines 194/200 (redox path)
* `App\solvent_model_utils.py` lines 348/353 (dipole / HOMO-LUMO path)

Checked empirically on 11 probe molecules per model: the live code path produces
`[1,0]` for every anion and `[0,1]` for every neutral. **Zero all-zero one-hot blocks
for a trained class.** A cation (tetramethylammonium) still gives `[0,0]` - correct,
since no encoder was fitted on `Cationic` - and is flagged
`charge_class_in_training: False` rather than passing silently.

A full scan of every `.py` under `Documents\ML` for encoder `.transform(` calls
(`improve\00b_scan_transforms.py` -> `_out\00b_transform_sites.txt`) found no other
live site that builds a charge one-hot. The remaining raw-value call sites are the
two `.backup-2026-11-06.py` files (not live), one-off audit scripts under
`Fables_attempt\`, and the BDE path, whose encoder is on `Solvent` (`water`/`gas`),
not charge.

How much the fix is worth, measured as abs(live - old buggy path) over the probe set:

| model | max delta | mean delta |
|---|---|---|
| dipole_moment | 3.029 D | 0.548 D |
| oxidation_potential | 0.319 V | 0.142 V |
| homo_lumo_gap | 0.280 eV | 0.125 eV |
| reduction_potential | 0.0004 V | 0.0001 V |

Worth noting: on the **current deployed reduction model the charge one-hot barely
matters at all** (max 0.4 mV). Cell 34's "up to 0.43 V, trifluoroacetate
-1.89 -> -2.32" was measured on the v3 fp+charge model; once the 186 RDKit 2D
descriptors went in with 5b, the charge bit became redundant - the descriptor block
already encodes it. The other three models still move materially, so the fix was
real and is still load-bearing for them.

### 2. reduction_potential retuned the right way: FIXED_XGB_PARAMS still win.

Scripts: `improve\02_build_reduction_data.py` (reproduces 5b exactly: 830 -> 825 rows
after the per-headgroup Tukey screen, same 5 anionic molecules dropped, 186
descriptors, 2,236 features), `improve\03_reduction_tune.py` ->
`_out\03_reduction_tune.txt` / `.json`.

40 Optuna trials whose **objective is the mean holdout MAE over five repeated 15%
grouped holdouts** (`GroupShuffleSplit` seeds 42-46, grouped on InChIKey) - not
single-split CV MAE, which is what failed in 5b. Seeds 47-51 were held back and never
selected on, because selecting on the same five holdouts you report makes the
reported mean optimistic.

| params | MAE (seeds 42-46) | RMSE | R2 | MAE (held-back 47-51) |
|---|---|---|---|---|
| FIXED_XGB_PARAMS | **0.2624 +/- 0.0455** | 0.387 +/- 0.072 | 0.711 +/- 0.070 | **0.2509 +/- 0.0422** |
| Optuna winner (5-seed objective) | 0.2539 +/- 0.0420 | 0.371 +/- 0.069 | 0.735 +/- 0.057 | 0.2581 +/- 0.0422 |

delta on the selection seeds -0.0084 V against a split-to-split sd of 0.0455 V;
delta on the held-back seeds **+0.0072 V (worse)**. Per-seed, the tuned params win on
3 of the 5 selection seeds and lose on 5 of 5 check seeds.

**Not a win.** The gain is a fifth of the split-to-split spread and it does not
reproduce out of sample. `FIXED_XGB_PARAMS` stand, now for a second and stronger
reason: it is not just that single-split CV picked badly in 5b, it is that this
model's hyperparameters do not matter at the resolution the data can measure.
Winning params recorded (params only, no model file) in
`ML_Models\reduction_potential_v4_tuned_params.json`.

Per-class, with the fixed params: Anionic MAE 0.2252 +/- 0.0654 (R2 0.751),
Neutral 0.2787 +/- 0.0415 (R2 0.667). Reduction's weakness is not an anion problem.

### 3. dipole_moment: five new ideas, none of them survive the noise.

Scripts: `improve\04_build_dipole_data.py` (reproduces 5c: 2,832 -> 2,827 rows under
the charge-stratified Tukey screen, dropping 2 anionic + 3 neutral exactly as 5c
reports; Anionic 902 rows mean 13.06 D sd 6.19, Neutral 1,925 rows mean 3.60 D sd
2.17; 2,240 features), `improve\05_dipole_experiments.py` ->
`_out\05_dipole_experiments.txt` / `.json`.

5c already settled that descriptors help, that one joint model beats per-class
models, that splitting by solvent is worse, and that per-class conformal quantiles
fix the intervals. None of that was redone. What was tested is new: class-weighted
training, an explicit charge x descriptor interaction block, a log1p target, their
combinations, and a retune whose objective is the five-seed mean (5c's failed study
used single-split CV MAE).

All on seeds 42-46, baseline = the deployed 5c configuration with FIXED_XGB_PARAMS:

| variant | overall MAE | Anionic MAE | Neutral MAE | R2 |
|---|---|---|---|---|
| **baseline (deployed 5c config)** | **1.0227 +/- 0.0642** | **1.6337 +/- 0.1181** | 0.7270 +/- 0.0486 | 0.9287 |
| A1 anion weight x1.5 | 1.0421 +/- 0.0581 | 1.6699 +/- 0.1474 | 0.7406 | 0.9263 |
| A2 anion weight x2.13 (inv freq) | 1.0491 +/- 0.0566 | 1.6543 +/- 0.1468 | 0.7581 | 0.9287 |
| A3 anion weight x3.0 | 1.0508 +/- 0.0542 | 1.6398 +/- 0.1420 | 0.7672 | 0.9261 |
| B charge x descriptor interaction | 1.0461 +/- 0.0784 | 1.7214 +/- 0.0946 | 0.7181 | 0.9278 |
| C log1p target | 1.0297 +/- 0.0620 | 1.6625 +/- 0.0692 | 0.7242 | 0.9261 |
| D1 log1p + interaction | 1.0436 +/- 0.0700 | 1.7192 +/- 0.1098 | 0.7146 | 0.9234 |
| D2 log1p + anion x2.13 | 1.0506 +/- 0.0888 | 1.7391 +/- 0.1623 | 0.7179 | 0.9218 |
| E retuned, 5-seed objective (30 trials) | 1.0308 +/- 0.0717 | 1.6373 +/- 0.1160 | 0.7366 | 0.9278 |

**Every variant is nominally WORSE than the baseline, and every difference is inside
the 0.064 D split-to-split spread.** Nothing here is claimable in either direction,
but the direction is consistent: eight different attempts and not one of them pointed
the other way. Baseline on the held-back seeds 47-51: MAE 0.9775 +/- 0.0996, Anionic
1.5683 +/- 0.2412 - consistent with the deployed metadata's single-split 1.5011.

Specifically, and this is the useful part:

* **Class weighting does nothing for the anions.** Upweighting anionic rows 1.5x,
  2.13x and 3x moved anionic MAE by +0.04, +0.02 and +0.01 D - i.e. not at all -
  while steadily *degrading* neutrals (0.727 -> 0.767). The anion error is not a
  sampling-weight problem; the model is not underfitting anions for lack of
  attention, it simply cannot resolve them from this representation.
* **An explicit charge x descriptor interaction makes anions worse** (1.63 -> 1.72)
  and neutrals slightly better. Doubling the descriptor block halves the effective
  evidence per anionic split; the trees were already reconstructing the interaction
  from the one-hot bit more cheaply.
* **A log1p target does not help either**, which is the mildest surprise: the error
  does scale with magnitude, but fitting on the log scale trades large-anion accuracy
  for small-neutral accuracy at roughly par.
* **Retuning with the correct five-seed objective lost here too** (1.0308 vs 1.0227).
  Same conclusion as reduction: hyperparameters are not where dipole's error lives.

What this leaves: the anionic subset's 1.63 D is, on this evidence, a property of the
data and the features, not of the fit. Anion dipoles average 3.6x a neutral's and
span 1.2-48.7 D on 902 rows / ~270 molecules. The next thing worth trying is not
another reweighting - it is more anionic molecules, or a feature that actually
describes charge delocalisation geometry (the fingerprint and 2D descriptors are both
blind to where the charge sits in space). Not attempted here.

### 4. Scale-relative summary: `model_analysis_summary_scaled.csv`

Script: `improve\06_scaled_summary.py` -> `ML_Models\model_analysis_summary_scaled.csv`
and `_out\06_scaled_summary.txt`. **A new file.** `model_analysis_summary.csv` and
`partition_analysis_summary.csv` were not modified. All of their original columns are
carried through; BDE is appended from `model_metadata.json` and flagged as such.

Added: `prop_IQR`, `prop_SD`, `prop_p1`, `prop_p99`, `prop_p1_p99_range`, `prop_min`,
`prop_max`, `prop_n` (the target's own spread, measured on the rows each model is
gated to train on), `MAE_over_IQR`, `MAE_over_SD`, `MAE_pct_p1_p99`, plus
`deployed_holdout_MAE` / `deployed_MAE_over_IQR` and `five_seed_MAE_mean` /
`five_seed_MAE_over_IQR` with a verdict against each, and `verdict_original` kept
beside `verdict_scaled`.

| model | MAE | R2 | IQR | MAE/IQR | MAE/SD | verdict was | verdict now |
|---|---|---|---|---|---|---|---|
| BDE (deployed Oct 2026) | 1.145 kcal/mol | 0.980 | 27.21 | 0.042 | 0.045 | - | STRONG |
| BDE (archived Jun 2026) | 1.634 | 0.968 | 27.21 | 0.060 | 0.064 | - | STRONG |
| homo_lumo_gap | 0.212 eV | 0.944 | 2.448 | 0.087 | 0.133 | STRONG | STRONG |
| logKaw | 0.569 | 0.948 | 5.396 | 0.105 | 0.149 | STRONG | STRONG |
| oxidation_potential | 0.206 V | 0.876 | 1.748 | 0.118 | 0.190 | STRONG | STRONG |
| logKow | 0.296 | 0.889 | 1.843 | 0.161 | 0.218 | STRONG | **USABLE** |
| dipole_moment | 1.208 D | 0.897 | 6.171 | 0.196 | 0.205 | STRONG | **USABLE** |
| reduction_potential | 0.273 V | 0.658 | 0.661 | 0.413 | 0.365 | USABLE | **WEAK** |

Threshold used, and it is a judgement call, not a derived constant:
`MAE/IQR <= 0.15` STRONG, `<= 0.33` USABLE, else WEAK. Reasoning: 0.33 is where the
typical error reaches a third of the central spread, past which the model cannot
reliably tell a 1st-quartile molecule from a 3rd-quartile one; 0.15 is roughly where
these models' own MAE/IQR values separate into two clusters (0.04-0.12 and
0.16-0.41), so it splits the existing population rather than being imposed on it.
It confirms the corrected ranking in the 2026-12-03 entry above.

**One caveat on the input numbers.** `model_analysis_summary.csv` predates the
promotion of 5b/5c, so its dipole (1.208) and reduction (0.273) MAEs belong to the
retired v3 models. Against the deployed artifacts and the five-seed means measured
today:

| model | summary MAE/IQR | deployed holdout MAE/IQR | five-seed MAE/IQR | verdict on five-seed |
|---|---|---|---|---|
| dipole_moment | 0.196 | 0.150 (MAE 0.927) | **0.166** (1.0227 +/- 0.0642) | USABLE |
| reduction_potential | 0.413 | 0.367 (MAE 0.243) | **0.397** (0.2624 +/- 0.0455) | WEAK |

The deployed figure is one 15% grouped holdout (seed 42) and flatters both models;
the five-seed mean is the honest one. Dipole lands at 0.166 either way - still not
STRONG, and the single-split 0.150 that would just scrape in is exactly the kind of
number not to lean on. Also note BDE's current deployed model is MAE 1.145 / R2
0.980, not the 1.667 / 0.955 quoted earlier - that pair comes from
`_archive_pre_october_2026\model_metadata_parent_holdout.json` (June 2026). Both rows
are in the new CSV.

### What I am NOT claiming

* Not claiming the Optuna params beat FIXED_XGB_PARAMS for either model. They do not.
* Not claiming any dipole variant improves the anionic subset. None does, and
  nothing in either direction exceeds the spread.
* Not claiming the deployed reduction model is insensitive to charge_class in
  general - only that on the probe set its predictions move by under 1 mV, because
  the descriptor block subsumes the charge bit.
* Not claiming the MAE/IQR thresholds are principled beyond the reasoning given.
* Nothing was promoted; the promote cells stay commented out.

### Files written

New, under `ML_Models\improve\`: `lib_repeated_holdout.py` (the five-seed scorer, the
only thing the experiments are allowed to select on), `00_scan_charge_casing.py`,
`00b_scan_transforms.py`, `00c_dump_notebook.py`, `01_verify_charge_bug.py`,
`02_build_reduction_data.py`, `03_reduction_tune.py`, `04_build_dipole_data.py`,
`05_dipole_experiments.py`, `06_scaled_summary.py`, `_probe_timing.py`, plus `_out\`
(reports and CSV/JSON results) and `_cache\` (`reduction_5b.npz`, `dipole_5c.npz`,
the two Optuna sqlite files).

New, under `ML_Models\`: `model_analysis_summary_scaled.csv`,
`reduction_potential_v4_tuned_params.json` (parameters only - no model, encoders,
fps or metadata were written under any prefix).

Unchanged: every `*_model.pkl`, `*_encoders.pkl`, `*_training_fps.pkl`,
`*_metadata.json`, `model_analysis_summary.csv`, `partition_analysis_summary.csv`,
`Other_ML_Models (2).ipynb`, `src\property_utils.py`, `App\solvent_model_utils.py`.

---

## 2026-12-03 21:42 � Strong acids: does the ANION DFT get logKaw right? No.

Nate asked whether the anion calculation rescues the two strong-acid outliers.
Checked by collapsing acid and conjugate base onto a common neutralised skeleton
(they have different InChIKeys, so an InChIKey join misses the pair).

| | 4:2 FTS | 6:2 FTS |
|---|---|---|
| experimental logKaw | -1.05 | -0.80 |
| neutral DFT (used in benchmark) | -7.21 (err -6.16) | -5.95 (err -5.15) |
| **anion DFT** | **-41.20 (err -40.15)** | **-39.87 (err -39.07)** |

The anion value is not a bug: desolvating a bare sulfonate into the gas phase
carries an enormous penalty, so the computed air-water partition coefficient
collapses to essentially zero. It is the right answer to the wrong question.

### The important part: the error runs the WRONG WAY for a protonation story

If ionisation were the explanation, the measured value should be MORE negative
than the neutral calculation, because only the small neutral fraction can
volatilise. Instead the measurement is about **six orders of magnitude more
volatile** than our neutral DFT (-1.05 against -7.21). No protonation argument
produces that.

So either our neutral DFT is badly wrong for sulfonic acids specifically, or
those measurements are not molecular equilibrium Kaw values. The second is more
likely: fluorotelomer sulfonates are surfactants that enrich at the air-water
interface, which inflates apparent air-side concentration, and -1.05 is
implausibly volatile for any sulfonic acid. Both values are from
**Abusallout2022, the one source tiered `disputed`** in our own audit.

**Consequence:** excluding the two strong acids from the logKaw fit is now
defensible on chemistry rather than on convenience. That is the answer if Carla
asks why two of ten points were dropped. It also means the open November
judgement call ("should fluorotelomer sulfonates be excluded as strong acids?")
can be closed: yes, but state the reason as a measurement-type mismatch, not as
a protonation-state mismatch.


---

## 2026-12-03 -- Cheap 3D descriptors tested on dipole_moment and reduction_potential: NO GAIN

Everything previously tested on these two models was 2D. Both targets are 3D
electronic properties, so one cheap conformer plus RDKit's 3D descriptor block was
the one untested direction. It was tested. It does not help either model.

All work in `C:\Users\nateb\Documents\ML\ML_Models\improve3d\`. No deployed model
file was touched. Hyperparameters, 2D feature sets and charge-class splitting were
NOT re-litigated: sections 5b/5c settled those.

### Protocol

Reused `improve\lib_repeated_holdout.py` unchanged: GroupShuffleSplit on InChIKey,
15% holdout, selection seeds 42-46, held-back seeds 47-51, descriptor imputation
per split from dev medians only, `FIXED_XGB_PARAMS` as deployed.

The cached matrices in `improve\_cache\` do not store SMILES, and the 3D block has
to align row for row, so `01_rowmap.py` replays the gating and Tukey screen and
then verifies the replay against the cached arrays **element by element** (y,
groups, charge, and solvent for dipole). All checks identical; the script aborts if
any fails. 3D columns are appended to the end of the deployed matrix, so every
comparison is "deployed features" vs "deployed features + 3D" on the same splits.

Row-map facts worth recording:
- reduction: 825 rows / 825 molecules, **Neutral 551, Anionic 274** -- reduction is
  NOT all-neutral, contrary to the working assumption. 33% of its rows are anionic.
- dipole: 2827 rows / 881 molecules, Neutral 1925, **Anionic 902** (as expected).
- reduction target spread, re-measured on these exact rows: median -1.954,
  IQR 0.653 V, middle 60% [-2.324, -1.419], **44.7% of values within +/-0.25 V of
  the median**. Judge reduction by MAE against that 0.653 V IQR, not by R2.

### Featurisation -- genuinely cheap, and the claim is substantiated

AddHs -> `EmbedMolecule` with ETKDGv3, randomSeed 0xC0FFEE -> `MMFFOptimizeMolecule`
(UFF fallback). **ONE conformer**, no ensembles.

**Wall clock: 6.8 s for all 882 unique molecules (7.7 ms/mol)**, of which embed 3.2 s,
optimisation 2.7 s, and all six descriptor blocks together 0.53 s. Cached to
`_cache\desc3d.parquet` keyed by canonical SMILES, conformers to `_cache\conformers.sdf`,
so a re-run recomputes nothing.

Embed success, recorded for every molecule, nothing silently dropped:

| charge class | n | embedded | rate | forcefield |
|---|---|---|---|---|
| Anionic | 287 | 287 | **100.0%** | MMFF 287 |
| Neutral | 595 | 595 | **100.0%** | MMFF 594, UFF 1 |

Zero embed failures, zero parse failures, zero rows without a conformer in either
dataset, and zero columns above 5% non-finite. The worry about charged species was
unfounded at the embedding stage. 27 of 912 columns were constant and dropped,
leaving 885: 11 core shape/inertia terms (Asphericity, Eccentricity,
InertialShapeFactor, NPR1, NPR2, PMI1/2/3, RadiusOfGyration, SpherocityIndex, PBF)
plus AUTOCORR3D 80, RDF 210, MORSE 224, WHIM 114, GETAWAY 273. All five long blocks
computed in under 0.2 ms/mol each, so none was dropped for cost.

### Results, selection seeds 42-46 (mean +/- sd over five grouped holdouts)

REDUCTION (MAE in V; baseline sd 0.0455 is the spread a gain must beat):

| arm | cols | MAE | R2 | Anionic MAE | Neutral MAE | paired delta vs baseline | seeds won |
|---|---|---|---|---|---|---|---|
| baseline | 2236 | **0.2624 +/- 0.0455** | 0.711 +/- 0.070 | 0.2252 | 0.2787 | -- | -- |
| +3D core | 2247 | 0.2702 +/- 0.0414 | 0.703 | 0.2377 | 0.2849 | +0.0079 +/- 0.0103 | 2/5 |
| +3D full | 3121 | 0.2926 +/- 0.0372 | 0.674 | 0.2615 | 0.3063 | +0.0302 +/- 0.0330 | 1/5 |
| 3D only core | 2061 | 0.2844 +/- 0.0416 | 0.671 | 0.2571 | 0.2967 | +0.0220 +/- 0.0334 | 2/5 |
| 3D only full | 2935 | 0.3184 +/- 0.0437 | 0.608 | 0.3005 | 0.3264 | +0.0561 +/- 0.0373 | 0/5 |

DIPOLE (MAE in D; baseline sd 0.0642):

| arm | cols | MAE | R2 | Anionic MAE | Neutral MAE | paired delta vs baseline | seeds won |
|---|---|---|---|---|---|---|---|
| baseline | 2240 | **1.0227 +/- 0.0642** | 0.9287 | **1.6337 +/- 0.1181** | 0.7270 +/- 0.0486 | -- | -- |
| +3D core | 2251 | 1.0375 +/- 0.0583 | 0.9279 | 1.6520 +/- 0.1238 | 0.7414 +/- 0.0719 | +0.0148 +/- 0.0275 | 1/5 |
| +3D full | 3125 | 1.0887 +/- 0.0979 | 0.9111 | 1.8476 +/- 0.2140 | 0.7210 +/- 0.0491 | +0.0660 +/- 0.0478 | 1/5 |
| 3D only core | 2065 | 1.1077 +/- 0.1120 | 0.9107 | 1.8415 +/- 0.2139 | 0.7542 +/- 0.1006 | +0.0850 +/- 0.0875 | 1/5 |
| 3D only full | 2939 | 1.1963 +/- 0.1475 | 0.8841 | 2.1130 +/- 0.3245 | 0.7532 +/- 0.0907 | +0.1736 +/- 0.0958 | 0/5 |

**Every single arm is worse than baseline on both targets.** There was no apparent
gain to carry forward, so the held-back check was run on the least-bad arm rather
than on a candidate winner.

### Held-back seeds 47-51 (never selected on)

| target | arm | MAE | Anionic MAE | Neutral MAE | paired delta | seeds won |
|---|---|---|---|---|---|---|
| reduction | baseline | 0.2509 +/- 0.0422 | 0.2383 | 0.2569 | -- | -- |
| reduction | +3D core | 0.2628 +/- 0.0442 | 0.2379 | 0.2748 | **+0.0119 +/- 0.0075** | 0/5 |
| dipole | baseline | 0.9781 +/- 0.0995 | 1.5683 +/- 0.2412 | 0.7168 | -- | -- |
| dipole | +3D core | 0.9720 +/- 0.1017 | 1.5748 +/- 0.2933 | 0.7055 | -0.0061 +/- 0.0346 | 4/5 |

Reduction is worse on the held-back seeds too, consistently, 0/5 seeds. Dipole's
+3D core arm is nominally 0.006 D better on the held-back seeds -- but it was
0.015 D *worse* on the selection seeds, the difference is a fifth of its own
seed-to-seed sd, and the anion subset (the entire hypothesis) got slightly worse.
That is a sign flip inside the noise, not a win.

### The anion hypothesis specifically

The 5c conclusion was that the residual anion error looks like charge-delocalisation
geometry that 2D features are blind to. If so, 3D shape should have helped anions
most. It did the opposite: dipole anionic MAE went 1.6337 (baseline) -> 1.6520
(+3D core) -> 1.8476 (+3D full), and the 3D-only arms reach 2.1130. Whatever the
anion error is, **one MMFF-relaxed conformer's shape and distance distributions do
not contain it.** That is informative: the hypothesis is not refuted in general, but
the cheap route to it is closed. Charge delocalisation is an electron-density
property; molecular shape is a weak proxy for it, and a single gas-phase MMFF
geometry of an anion may not even be the relevant conformer in solution.

### Which 3D descriptors carried any gain (XGBoost gain share, seed 42)

- dipole, +3D full: cat 38.7%, **RDF 22.7%**, 2D 12.9%, GETAWAY 10.7%, MORSE 7.1%,
  WHIM 4.0%, AUTOCORR3D 3.5%, core 0.4%. Top singles RDF_121, RDF_123, RDF_61.
- reduction, +3D full: **GETAWAY 26.1%**, cat 21.6%, 2D 17.2%, MORSE 9.8%,
  core 9.7%, WHIM 7.2%, RDF 4.4%, AUTOCORR3D 4.0%. Top singles D3_PMI1, GETAWAY_191.
- With only the 11 core terms present they take 4.8% (dipole) and 2.3% (reduction)
  of the gain and still make MAE worse.

This is the textbook signature of noise absorption: the long blocks take a quarter
to a third of the model's gain, displace the 2D descriptors that were actually
earning it (2D drops from 43.7% to 12.9% on dipole), and holdout error rises. High
importance here is evidence against these features, not for them.

### What I am NOT claiming

- NOT that 3D information is irrelevant to dipole or reduction potential. Only that
  **RDKit's 3D descriptors from one cheap MMFF conformer** add nothing here.
- NOT that a conformer ensemble, Boltzmann-weighted descriptors, xTB/DFT-level
  geometries, partial-charge-weighted 3D terms (e.g. CPSA/charged-surface descriptors),
  or a 3D-aware GNN would fail. None of those were tested; this run was explicitly
  the cheap option.
- NOT that the dipole held-back 0.006 D difference is a real improvement. It is a
  sign flip inside the noise and the anion subset moved the wrong way.
- NOT a new hyperparameter, 2D feature or charge-split result. Those were not touched.
- NOT a statement that reduction's R2 improved or could not. Reduction's ceiling here
  is mostly the target's narrow range (IQR 0.653 V, 44.7% of values within +/-0.25 V
  of the median); an MAE of 0.25-0.26 V is ~0.39 of that IQR, which is the number to
  quote, not R2 = 0.71.
- NOT a recommendation to promote anything. No deployed file was written.

### Verdict

Do not promote. The 3D block is cheap enough to keep cached (6.8 s, and the parquet
is there if a later idea needs geometries), but it does not belong in either model.
The next idea for the anion error has to carry charge/electron-density information,
not shape.

### Files written

- `ML_Models\improve3d\00_probe_env.py` + `_out\00_probe.txt` -- capability and timing probe
- `ML_Models\improve3d\01_rowmap.py` + `_out\01_rowmap.txt` -- verified row map
- `ML_Models\improve3d\02_featurise_3d.py` + `_out\02_featurise.txt` -- conformers and 3D descriptors
- `ML_Models\improve3d\03_run_arms.py` + `_out\03_arms.txt`, `_out\03_arms.json` -- the five arms
- `ML_Models\improve3d\_cache\rows_reduction.csv`, `rows_dipole.csv`, `smiles_todo.csv`
- `ML_Models\improve3d\_cache\desc3d.parquet` (882 x 912), `desc3d_meta.json`,
  `embed_status.csv`, `conformers.sdf`
- `_out\00_stdout.txt`, `01_stdout.txt`, `02_stdout.txt`, `03_stdout.txt`

---

## 2026-12-03 -- Clean data export for the collaborator

Built two self-contained CSVs plus a README in a new folder,
`C:\Users\nateb\Documents\ML\data_export\`. Nothing outside that folder was modified.

### Files written

- `data_export\PFAS_BDE_all_bonds_CLEAN_12253rows.csv` -- 12,253 rows, 642 parent
  molecules. One row = one bond, in one parent, in one solvent (Water 6,310 / DMSO 3,160 /
  Gas 2,783). Built from `Data\BDE_Table.csv`.
- `data_export\PFAS_parent_molecules_features_2833rows.csv` -- 2,833 rows, 882 molecules,
  677 InChIKey skeletons (acid/anion families). One row = one parent molecule, in one
  protonation state, in one solvent. The `is_q0_parent` subset of `Data\main_table.csv`.
- `data_export\README.md` -- grain, every column with units, level of theory, flags,
  exclusions, provenance.

### Filename trap, verified by row count

- `BDE_Table.csv` = 12,253 = the clean table.
- `BDE_Table_outliers_removed.csv` = 558 = the LIST OF OUTLIERS removed, not a clean table.
- `main_table.csv` = 11,393 = the clean table.
- `main_table_outliers_removed.csv` = 201 = the list of individual VALUES blanked (long
  format, `property` column), rows were kept.
- Raw BDE file fully accounted for: 12,815 = 12,253 clean + 558 outliers + 4 failed
  calculations with BDEs around 149,310 kcal/mol (all gas phase, in neither list).

Outputs are named with their row counts so the confusion cannot repeat.

### Findings worth keeping

- **`Bond_Index` semantics pinned down.** It is the bond index in
  `Chem.AddHs(Chem.MolFromSmiles(Parent_SMILES))` -- heavy atoms in SMILES order, then the
  hydrogens appended. Checked on all 12,253 rows against the source `bond_type` label: 0
  mismatches, 0 out-of-range. The export now carries explicit `atom_index_1/2` and
  `atom_element_1/2`.
- **The 111 blank-`bond_type` rows are all ring bonds**, 111 of 111 by RDKit. Breaking a
  ring bond gives one diradical, hence the blank `Frag2_SMILES`. Kept, flagged
  `is_ring_bond`, `bond_atoms` derived from structure.
- **The nitro per-atom-charge bug is not in `main_table.csv`.** `formal_charge` there equals
  `Chem.GetFormalCharge` on all 11,393 rows exactly. The bug would have hit 85 rows (57 in
  the parent set), all nitro-containing and all net neutral. The "39 of 312" figure does not
  reproduce against the current files -- probably an earlier build.
- **`protonation_state` in `main_table.csv` is misnamed** (q0 -> "neutral", q-1 ->
  "anionic"; excess charge, not protonation). The export's `protonation_state` is rebuilt
  from net charge instead, and cross-checked against the BDE table's independent
  `Protonation` label: perfect agreement, 7,885 Protonated = net 0, 4,368 Deprotonated =
  net -1 (4,083) or -2 (285), zero crossover.
- **`headgroup` disagrees with structure on 448 of 882 parent molecules** and defaults
  unmatched molecules to `Carboxylate` (324 of those have no recognised head group at all).
  Export carries both `head_group_reported` and `head_group_from_structure`; nothing
  overwritten. Any result grouped by the old column is worth rechecking.
- **The omega mangling is a display artefact, not corruption.** `Neutral_table_full.csv` and
  `Anion_table_full.csv` store proper UTF-8 omega (1,354 and 298 occurrences, both decode
  cleanly, `?B97` appears zero times). The export writes `wB97X-V/def2-TZVPD` in pure ASCII;
  both output CSVs contain no non-ASCII byte at all.
- **Level of theory is documentation, not data.** Neither `BDE_Table.csv` nor
  `main_table.csv` has a method column. wB97X-V/def2-TZVPD is corroborated by the
  `BDE_wB97X-V` column name, `ML\README.md`, `App\pages\2_About.py` (which quotes 12,253
  bonds / 642 parents, matching exactly), and `Method_Name` in the two `*_table_full.csv`
  files. Two gaps: `ML\README.md` says `def2-TZVP` in one line and `def2-TZVPD` elsewhere;
  and the **solvent model is recorded nowhere** in these tables, so none is claimed.
- `has_imaginary` kept, renamed, nothing dropped: 2,335 of 11,393 in `main_table`; 299 of
  2,833 in the export's parent set; in the BDE export 865 of 12,253 rows have a flagged
  parent geometry and 2,867 have a flagged parent or fragment
  (`any_geometry_has_imaginary_frequency`).
- `bde_offset` excluded as undocumented, per decision.

### Deviation from the brief

File 2's grain includes **solvent** (2,833 rows for 882 molecules), not one row per molecule
per protonation state. Dipole, HOMO-LUMO gap and the redox potentials are solvent-specific,
and solvent coverage is uneven (349 molecules have 4 solvents, 385 have 3, 134 have 2, 14
have 1), so collapsing would mean discarding DFT numbers or inventing averages. Stated
plainly at the top of the File 2 section of the README.


---

## 2026-12-04 — Is PM7 good enough to be a feature? (`C:\Users\nateb\Documents\ML\pm7_proof\`)

Two measurements, put side by side: how much irreducible noise a semiempirical quantum property carries, and how much noise a feature can carry before it stops helping a downstream model.

### What was MEASURED

**Part 1 — semiempirical error against the ωB97X-V reference**, on the molecules carrying both levels in `Data\Neutral_table_full.csv`. The headline statistic is the scatter left after fitting `reference ~ a*semiempirical + b`, because a model absorbs offset and scale for free and only the leftover scatter destroys information.

| property | method | n | irreducible scatter | ÷ own spread | affine R² | slope |
|---|---|---|---|---|---|---|
| bde | GFN2-xTB | 104 | 12.371 kcal/mol | 0.70 | 0.368 | 0.521 |
| bde | pm7 | 166 | 7.291 kcal/mol | 0.39 | 0.776 | 0.646 |
| dipole | GFN2-xTB | 81 | 0.607 D | 0.80 | 0.550 | 0.566 |
| dipole | pm7 | 285 | 0.707 D | 0.77 | 0.485 | 0.691 |
| ea_vert | GFN2-xTB | 139 | 0.990 eV | 0.61 | 0.624 | 0.316 |
| ea_vert | pm7 | 150 | 0.935 eV | 0.58 | 0.628 | 0.613 |
| entropy | GFN2-xTB | 147 | 0.652 kcal/mol | 0.06 | 0.994 | 0.909 |
| entropy | pm7 | 191 | 1.059 kcal/mol | 0.08 | 0.991 | 0.773 |
| ip_vert | GFN2-xTB | 138 | 0.916 eV | 0.52 | 0.701 | 0.916 |
| ip_vert | pm7 | 146 | 0.951 eV | 0.61 | 0.705 | 0.914 |
| zpe | GFN2-xTB | 147 | 1.407 kcal/mol | 0.08 | 0.994 | 1.082 |
| zpe | pm7 | 191 | 2.130 kcal/mol | 0.07 | 0.993 | 1.020 |

Reading: **dipole and BDE fail, ZPE and entropy do not.** PM7's dipole keeps an affine R² of only ~0.48 despite a respectable-looking mean error, which is the whole point of using scatter rather than MAE. PM7's BDE error is mostly systematic (offset ~-20 kcal/mol, slope ~0.65) and still leaves ~7.3 kcal/mol of scatter. ZPE and entropy come through at affine R² > 0.99 and are perfectly usable.

**GFN2-xTB fails in the same places**, and on BDE rather worse than PM7. That matters: it makes the finding a statement about semiempirical theory at this level, not about PM7 specifically.

**Part 2 — error versus fluorination. NEGATIVE RESULT, reported as found.** The expectation was that semiempirical error would grow with fluorine content. It does not.

| property | method | n | Spearman \|resid\| vs n_F | perm p |
|---|---|---|---|---|
| bde | GFN2-xTB | 104 | 0.161 | 0.0965 |
| bde | pm7 | 166 | -0.285 | 0.0005 |
| dipole | GFN2-xTB | 81 | -0.007 | 0.9515 |
| dipole | pm7 | 285 | -0.076 | 0.1930 |
| ea_vert | GFN2-xTB | 139 | -0.126 | 0.1365 |
| ea_vert | pm7 | 150 | -0.150 | 0.0650 |
| entropy | GFN2-xTB | 147 | 0.177 | 0.0320 |
| entropy | pm7 | 191 | 0.124 | 0.0945 |
| ip_vert | GFN2-xTB | 138 | -0.030 | 0.7290 |
| ip_vert | pm7 | 146 | -0.220 | 0.0045 |
| zpe | GFN2-xTB | 147 | -0.005 | 0.9450 |
| zpe | pm7 | 191 | 0.120 | 0.0955 |

For PM7 BDE the correlation is **-0.29 (p ~ 0.001)** — error gets *smaller* with more fluorine, binned scatter falling ~8.7 -> ~4.6 kcal/mol. Likely explanation, offered as interpretation not measurement: the heavily fluorinated molecules here are mostly perfluoroalkyl chains and so are chemically monotonous, while the low-fluorine group is varied. **Drop the "it will be even worse for PFAS" line from the slide** — it is not supported by this dataset.

**Part 3 — noise tolerance of the DFT features.** Baseline and model are the repo's own config A1 (Morgan r=2/2048 + 8 RDKit descriptors, RandomForest 300) — verified to reproduce the published vapour_pressure baseline RMSE 1.066 to 4 dp. Noise is Gaussian at sigma = k x (column's IQR/1.349 on train), added to train and test alike. 8 seeds: 3 development, 5 held back and used for nothing until the final numbers. Differences taken paired within seed.

| endpoint | group | subset | n | clean gain (MAE) | k* half | k* zero | tolerance (abs) |
|---|---|---|---|---|---|---|---|
| boiling_point | all_dft | fluorinated | 115 | 4.0190 | 0.08 | 0.51 | 0.481 |
| boiling_point | bde | fluorinated | 115 | 4.8682 | 0.08 | 0.46 | 0.503 |
| boiling_point | scalars7 | fluorinated | 115 | 0.9794 | 0.05 | 0.10 | 0.053 |
| vapour_pressure | all_dft | all | 679 | 0.0045 | 0.00 | 0.01 | 0.029 |
| vapour_pressure | all_dft | fluorinated | 50 | 0.2303 | 0.39 | 1.11 | 2.516 |
| vapour_pressure | bde | fluorinated | 50 | 0.1673 | 0.52 | 0.95 | 3.498 |
| vapour_pressure | redox | fluorinated | 50 | 0.1486 | 0.28 | 0.45 | 0.131 |
| vapour_pressure | scalars7 | all | 679 | 0.0207 | 0.07 | 0.15 | 0.093 |
| vapour_pressure | scalars7 | fluorinated | 50 | 0.2376 | 0.34 | 0.85 | 0.476 |

**The verdict — measured noise against measured tolerance, same units.**

Only the rows with a measurable clean advantage can be given a verdict; the rest are listed so the gaps are visible.

| endpoint | feature | subset | method | measured noise | tolerance (half) | ratio | verdict |
|---|---|---|---|---|---|---|---|
| boiling_point | bde | all | GFN2-xTB | 12.371 kcal/mol | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | bde | all | pm7 | 7.291 kcal/mol | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | bde | fluorinated | GFN2-xTB | 12.371 kcal/mol | 0.503 | 24.62 | hopeless |
| boiling_point | bde | fluorinated | pm7 | 7.291 kcal/mol | 0.503 | 14.51 | hopeless |
| boiling_point | dipole | all | GFN2-xTB | 0.607 D | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | dipole | all | pm7 | 0.707 D | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | dipole | fluorinated | GFN2-xTB | 0.607 D | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | dipole | fluorinated | pm7 | 0.707 D | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | redox | all | GFN2-xTB | 0.916 eV | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | redox | all | pm7 | 0.951 eV | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | redox | fluorinated | GFN2-xTB | 0.916 eV | n/a | n/a | untestable (no measurable clean advantage) |
| boiling_point | redox | fluorinated | pm7 | 0.951 eV | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | bde | all | GFN2-xTB | 12.371 kcal/mol | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | bde | all | pm7 | 7.291 kcal/mol | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | bde | fluorinated | GFN2-xTB | 12.371 kcal/mol | 3.498 | 3.54 | hopeless |
| vapour_pressure | bde | fluorinated | pm7 | 7.291 kcal/mol | 3.498 | 2.08 | hopeless |
| vapour_pressure | dipole | all | GFN2-xTB | 0.607 D | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | dipole | all | pm7 | 0.707 D | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | dipole | fluorinated | GFN2-xTB | 0.607 D | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | dipole | fluorinated | pm7 | 0.707 D | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | redox | all | GFN2-xTB | 0.916 eV | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | redox | all | pm7 | 0.951 eV | n/a | n/a | untestable (no measurable clean advantage) |
| vapour_pressure | redox | fluorinated | GFN2-xTB | 0.916 eV | 0.131 | 6.98 | hopeless |
| vapour_pressure | redox | fluorinated | pm7 | 0.951 eV | 0.131 | 7.24 | hopeless |

**Headline:** on the fluorinated cell the BDE block tolerates **0.50 kcal/mol** (boiling point) to **3.50 kcal/mol** (vapour pressure) of random error before half its advantage is gone, and is worth nothing at **2.78** and **6.40** kcal/mol. PM7's measured irreducible BDE scatter is **7.29 kcal/mol** and GFN2-xTB's is **12.37**. Both are past the zero-advantage point on both endpoints: a semiempirical BDE feature would be worse than no feature.

### What was CITED, not measured

Stewart JJP, *Optimization of parameters for semiempirical methods VI*, J Mol Model 2013;19(1):1-32, doi:10.1007/s00894-012-1667-x. Read from the source, not from memory:

- PM7 dipole average unsigned error **1.08 D** (PM6 0.82 D). Stewart calls the PM7 result disappointing.
- PM7 heat of formation AUE **4.01 kcal/mol** on 1,366 simple organics (PM6 4.42).
- For compounds of **H, C and F only**, PM7 is **worse than PM6**: 4.66 vs 3.91 kcal/mol for heats of formation, 0.026 vs 0.017 A for bond lengths. The method's own author documents fluorine as a weak spot.

Three figures could NOT be verified and are **not used anywhere**: a ~5.5 kcal/mol PM7 organics AUE (the source says 4.01), PM7 outliers above +30 kcal/mol, and ~7.32 kcal/mol for the best semiempirical methods on ABDE12.

### What I am NOT claiming

- **Not** that PM7 is bad at everything. ZPE and the entropy term come through at affine R² > 0.99 and would make fine features.
- **Not** that semiempirical error grows with fluorination. Measured here, it does not; for PM7 BDE it mildly shrinks. The published general-chemistry statement that PM7 struggles with H/C/F is a separate thing on a different set, and the two are not blended.
- **Not** that the direct comparison is complete. This used the molecules present at both levels in the local table; the rest of the PM7 output is on another server and was not available. `pending_server_check.py` runs the moment that file appears and will report plainly if the wider set is *tighter*, which would weaken the claim.
- **Not** that these endpoint RMSEs are the project's best numbers. The sweep uses one random forest, not the five-model blend, because the shape of the curve was the measurement.
- **Not** that the two sides of the comparison are the same population. PM7's scatter is measured on the quantum table; the tolerance is measured on the endpoint datasets. They are joined in absolute physical units, which is the weakest joint in the argument and the first place to push.
- **Not** that the DFT features are robustly valuable. Against a richer descriptor baseline (full RDKit set + MACCS, ~400 columns) the same DFT block was worth nothing on any endpoint tested, and hurt boiling point. The tolerance was therefore measured in the regime where the features look their best.
- **Not** a dipole tolerance threshold. Dipole alone does not help any endpoint tested, so there was no advantage to halve. Its measured PM7 noise is reported; the tolerance number to compare it against is missing.
- **Nothing** about how much PM7 work was done in total. Only the analysis overlap is quoted.

### Endpoints dropped, and why

- **melting_point** — the DFT block makes it worse on every cell, so there is no advantage to decay.
- **mdr1_efflux** — only the combined block helps (~4%), and it has no `run>=4` cell.
- **`run>=4 (PFAS)` cells everywhere** — 4 to 15 molecules. The percentages look dramatic and mean little, so no threshold uses them.

### Files

- `pm7_proof\PM7_Noise_Tolerance.ipynb`
- `pm7_proof\anchor_log.txt`
- `pm7_proof\anchors_raw.csv`
- `pm7_proof\append_progress_log.py`
- `pm7_proof\bde_reconstruction_check.json`
- `pm7_proof\build_notebook.py`
- `pm7_proof\cited_values.py`
- `pm7_proof\featcache\`
- `pm7_proof\feature_spreads.csv`
- `pm7_proof\figures\`
- `pm7_proof\figures.py`
- `pm7_proof\finish_log.txt`
- `pm7_proof\finish_pipeline.ps1`
- `pm7_proof\make_headline_json.py`
- `pm7_proof\paired_values.csv`
- `pm7_proof\part1_semiempirical_error.csv`
- `pm7_proof\part2_fluorination_bins.csv`
- `pm7_proof\part2_fluorination_trend.csv`
- `pm7_proof\pending_server_check.py`
- `pm7_proof\pm7_data.py`
- `pm7_proof\pm7_headline.json`
- `pm7_proof\pm7_tolerance_results.csv`
- `pm7_proof\run_sweep.py`
- `pm7_proof\semiempirical_error.py`
- `pm7_proof\sweep_log.txt`
- `pm7_proof\sweep_raw.csv`
- `pm7_proof\thresholds.py`
- `pm7_proof\thresholds_out.txt`
- `pm7_proof\tolerance_curves.csv`
- `pm7_proof\tolerance_lib.py`
- `pm7_proof\verdict_table.csv`

---

## 2026-12-04 — Campaign 26: the honest splits (cluster-out, leave-one-subclass-out) and spread on both model families

Two pieces of machinery that had been implemented in `lib/protocol.py` and never
fitted against — Butina cluster-out and leave-one-subclass-out by head group —
were fitted. The independent/classical tier was refitted multi-seed so it carries
a seed spread of its own. Everything new is under `rebuilds\campaign26\`; nothing
in `baseline\` or `claude_overnight\best_models.py` was modified.

### What ran

| split | what it asks | units fitted |
|---|---|---|
| `cluster_out` fold 0 | predict a structural neighbourhood never seen (whole Butina clusters held out, cutoff 0.6, ECFP4 2048, 5 folds, no cluster split across folds) | graph tier 11 of 13; independent tier 4 of 13 |
| `loso` | predict a PFAS subclass never seen | graph tier 5 of 6 (PFCA x4, PFECA x1); independent tier 0 of 6 |
| `shipped` | job 2: the published split, now with spread on BOTH families | independent tier 9 of 13, x 6 seeds |

28 of the 51 feasible priority-1-to-3 units are fitted: independent tier 12 of
32, graph tier 16 of 19. Priorities 4 and 5 were not started, on instruction.
Of the 35 priority-1-to-3 instances the queue lists, 3 are impossible rather
than unfinished: `thyroid_in_vitro__shipped` (train = 29, below the tier's
threshold) and both `atmospheric_oh_rate` instances (Zenodo deposit not
downloaded).

Seeds 42, 43, 44 selected on; 47, 48, 49 held back and never selected on. Arms
are the baseline's own: plain `gnn` as control plus that endpoint's best arm from
`results\GNN_ALL.csv`, and the full `best_models.model_zoo` plus its NNLS blend.

`thyroid_in_vitro` is absent from both hard splits by design: its largest Butina
cluster is 41% of its 39 molecules, so a cluster-out fold is either most of the
dataset or nothing, and it has no feasible family holdout. `atmospheric_oh_rate`
is still blocked on the Zenodo download.

### Headline 1 — on BOTH hard splits, nothing beats the plain-`gnn` control

Cluster-out, 11 endpoints, fluorinated tier and all tier alike: **zero arms clear
the control's seed spread.** Plain `gnn` is itself the best arm on 7 of 11
endpoints; on the other 4 the best arm's margin sits inside the spread. The four
near-misses, fluorinated tier, RMSE mean ± sd over seeds 42-44:

| endpoint | best arm | best | control `gnn` | verdict |
|---|---|---|---|---|
| fraction_unbound | gnn+bde+pre(bde) | 0.4838 ± 0.0207 | 0.5092 ± 0.0150 | inside spread |
| hlm_clearance | gnn+pre(patents) | 0.4877 ± 0.0228 | 0.4887 ± 0.0207 | inside spread |
| water_solubility | gnn+bde+pre(patents_bde) | 1.0855 ± 0.0840 | 1.1629 ± 0.0420 | inside spread |
| radiative_efficiency | gnn+bdescalars | 0.0806 ± 0.0100 | 0.0898 ± 0.0070 | inside spread |

LOSO, 5 family holdouts: 2 `worse-or-equal`, 3 `inside spread`, **zero wins.**

This is the round-25 finding surviving a harder test. It is a negative result and
it is the useful kind: the control is the model to beat, and no feature block or
pretrained encoder beats it once the test set stops containing near-copies of
training molecules.

### Headline 2 — which PFAS families the model generalises to, per family

Averaging across families would hide this. Per held-out family, graph tier, best
arm, select seeds (`LOSO_TABLE_alltier.csv`):

| endpoint | held out | n | MAE | MAE/IQR | R2 | holdout IQR vs full IQR | reads as |
|---|---|---|---|---|---|---|---|
| boiling_point | PFCA | 10 | 12.08 degC | 0.187 | 0.90 | 64.8 / 112.0 | generalises |
| boiling_point | PFECA | 11 | 11.91 degC | 0.297 | 0.94 | 40.1 / 112.0 | generalises, but sd 2.16 is large |
| vapour_pressure | PFCA | 10 | 1.245 log10 mmHg | 0.440 | 0.42 | 2.83 / 5.71 | fails — error >1 order of magnitude |
| water_solubility | PFCA | 15 | 1.541 log10 mol/L | 0.533 | **-0.09** | 2.89 / 2.96 | fails |
| melting_point | PFCA | 20 | 55.64 degC | 0.614 | **-0.60** | 90.6 / 135.5 | fails |

So: **boiling point transfers to an unseen perfluoroalkyl family; melting point,
water solubility and vapour pressure do not.** On the three that fail, the model
is at or worse than predicting the holdout's own centre. Read MAE/IQR, not R2 —
a family's property range is narrower than the dataset's, which is what drives R2
negative, and the IQR columns show by how much.

The held-back seeds agree: boiling_point/PFCA MAE/IQR 0.172 on 47-49 against
0.187 on 42-44; melting_point/PFCA 0.625 against 0.614. The one disagreement is
boiling_point/PFECA, 0.401 held-back against 0.297 select, consistent with that
unit's large seed sd.

### Headline 3 — job 2 corrects the published baseline table on 4 of 9 endpoints

`baseline\BASELINE_TABLE.csv` gave the graph rows a seed sd and the classical
rows a single fit at seed 0. With both families carrying spread, four endpoints
the table records as a win become **ties inside the spread**
(`JOB2_MULTISEED_TABLE.csv`, fluorinated tier, leak-free track):

| endpoint | classical best | graph best | gap | gap / pooled sd | was | now |
|---|---|---|---|---|---|---|
| fraction_unbound | 0.4776 ± 0.0044 | 0.4743 ± 0.0291 | 0.0033 (0.69%) | 0.11 | independent | **tie** |
| hlm_clearance | 0.4946 ± 0.0012 | 0.4865 ± 0.0089 | 0.0081 (1.64%) | 0.91 | GNN | **tie** |
| mdr1_efflux | 0.4748 ± 0.0104 | 0.4867 ± 0.0154 | 0.0119 (2.45%) | 0.64 | independent | **tie** |
| ppb_human | 0.4160 ± 0.0054 | 0.4200 ± 0.0083 | 0.0040 (0.95%) | 0.40 | independent | **tie** |

The five that survive: `radiative_efficiency` (GNN, 30.8%, 6.8 sd),
`rlm_clearance` (GNN, 10.7%, 4.6 sd), `solubility_ph68` (GNN, 8.1%, 2.2 sd),
`ppb_rat` (classical, 10.7%, 1.9 sd), `vapour_pressure` (classical, 6.9%, 1.3 sd).
So of the 9 endpoints scored so far the split is 3 graph / 2 classical, not
4 classical — the "4 of 5 go to the classical tier" reading of the old table was
partly an artefact of the classical tier having no error bars. Four endpoints are
not yet refitted (boiling_point, melting_point, water_solubility,
acute_oral_ld50) so the 5-of-14 headline is not yet fully restated.

### Two defects found and fixed

1. **`lib/protocol.py`'s FTS pattern matched any alkanesulfonic acid** — no CF2
   required anywhere, and FTS is tested first, so CHES buffer, taurine,
   ethanesulfonic acid and a cyanine dye were all labelled FTS. Of the 39
   molecules the old pattern called FTS in this pooled data, **every one contains
   zero fluorine**. Fixed to anchor on the perfluorinated carbon, which is what
   an n:2 fluorotelomer sulfonate (Rf-CH2-CH2-SO3H) has. No FTS holdout was ever
   fitted, and with the fixed classifier **no endpoint has a feasible FTS holdout
   at all** — there are no genuine fluorotelomer sulfonates in these datasets.
   `campaign26\feasibility26.py` recomputes feasibility from the live classifier
   and rejects any "PFAS subclass" with a non-fluorinated member;
   `campaign26\CAMPAIGN26_FEASIBILITY.csv` supersedes
   `baseline\SPLIT_FEASIBILITY.csv` for this purpose. The `headgroup` column in
   `main_table.csv` was not used anywhere in this campaign.
2. **`aggregate26._verdict` called any positive gap a win when both sides had
   sd 0 or NaN** — the pooled sd went NaN, both criteria evaluated to +infinity,
   and a gap of 1e-9 passed. It fired once, on a one-seed smoke-test row; that
   output was deleted and the unit refitted at six seeds. A one-seed arm now
   reports sd NaN rather than 0.0, so unknown spread does not read as measured
   zero variance.

### What I am NOT claiming

- **Not** that the DFT or BDE features are useless on these splits — only that
  no arm's margin over the plain-`gnn` control exceeds the seed spread. With 3
  select seeds the spread is coarse, and a coarse spread is easy to hide inside.
- **Not** a full campaign. 28 of 51 feasible priority-1-to-3 units are fitted.
  The independent tier reached only 4 of 13 cluster-out units and **none** of the
  6 LOSO units, so "graph vs classical under a family holdout" is **not
  answered** — every LOSO number here is a graph-tier-versus-its-own-control
  statement. Priorities 4 and 5 (the `fluorinated_other` holdouts, cluster-out
  folds 1-4) were not started.
- **Not** a restatement of the 5-of-14 headline. Four endpoints are missing from
  job 2.
- **Not** a result about PFAS as a class. The family holdouts are n = 10-20. Four
  of the five are PFCA; one is PFECA. Nothing was held out for PFSA, FOSA, FTOH
  or FTS, so three of the six subclasses in the classifier are untested and the
  fourth does not exist in this data.
- **Not** partition-variance-aware for cluster-out. Only fold 0 of 5 was fitted,
  so the cluster-out numbers carry model-seed spread but no partition spread.
- **Not** a claim that `claude_blend`'s spread is complete. Its NNLS weights are
  fitted once and held fixed across seeds, so its sd is a lower bound. The
  per-model arms are unaffected.
- **Not** a tuning result. No hyperparameter was touched; `FIXED_XGB_PARAMS` were
  left alone, as cell 32's 40-trial Optuna study says they should be.
- **Not** peeked at. Nothing was selected on the held-back seeds 47-49, and no
  test set was used for model selection at any point.

### Files

New, all under `rebuilds\campaign26\`:

- `lib26.py` — the two splits, MAE/IQR scoring, aggregation, seed-group bookkeeping
- `feasibility26.py`, `CAMPAIGN26_FEASIBILITY.csv`, `feasibility26.log` — family feasibility from the fixed classifier
- `verify_split.py`, `SPLIT_CHECK.csv`, `verify_split.log` — proof that the fast Butina partition equals `protocol.butina_clusters`, plus per-unit sizes, leakage and IQRs
- `run_classical.py` — independent tier, multi-seed, on all three splits
- `run_gnn.py` — graph tier on the hard splits
- `queue26.ps1`, `relaunch_gnn.ps1`, `logs\` — launchers and run logs
- `aggregate26.py`, `show_tables.py` — the tables and `TABLES.txt`
- `CAMPAIGN26_ALL.csv`, `CAMPAIGN26_AGG.csv` — every per-seed row; the audit trail
- `CLUSTEROUT_TABLE.csv`, `CLUSTEROUT_TABLE_alltier.csv`
- `LOSO_TABLE.csv`, `LOSO_TABLE_alltier.csv`
- `JOB2_MULTISEED_TABLE.csv`
- `results\*__classical.csv`, `results\*__gnn.csv` — per arm per seed
- `results\*_preds.npz` — per-compound predictions per seed, with leak flag, head group and applicability-domain similarity
- `PROVENANCE.md` — which file each headline number comes from, and the decision rule

Modified elsewhere:

- `gpu_watchdog.ps1` — `$pats` extended with `run_gnn.py`, `run_classical.py`, `queue26.ps1` so campaign 26's workers are suspended with the rest when a generation needs the card
- `claude_overnight\build_notebooks.py` — new section 13, "Campaign 26", reading the campaign tables; the old section 13 verdict is now section 14

### To finish it

```
cd C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds
powershell -ExecutionPolicy Bypass -File campaign26\queue26.ps1 -Workers 2 -Threads 4
python campaign26\aggregate26.py
```

Resumable: every unit skips itself if its CSV exists. Remaining at priority <= 3
is 9 units, dominated by the four giants (`boiling_point`, `melting_point`,
`water_solubility`, `acute_oral_ld50`) whose independent-tier fits are an order of
magnitude dearer than the rest. The single highest-value missing piece is the
**independent tier on the LOSO splits** — without it the family-holdout result is
a graph-tier-only statement.


#### Addendum, same session (later units)

`solubility_ph68__cluster_out__fold0` finished on the independent tier after the
section above was written (6,770 s for that one unit), taking the independent
tier to 5 of 13 cluster-out units. It does not change headline 1: the graph
tier's best arm there, `gnn+pre(patents)` at 0.5706 +/- 0.0112, is still inside
the control's spread (`gnn` 0.5724 +/- 0.0043).

It does add a fourth graph-vs-classical comparison on cluster-out. Where both
tiers exist, all-compound tier, the classical side wins 3 and ties 1:

| endpoint | classical best | graph best | gap | gap / pooled sd | winner |
|---|---|---|---|---|---|
| ppb_human | claude_blend 0.4861 +/- 0.0053 | gnn+bde 0.4912 +/- 0.0103 | 1.05% | 0.44 | tie |
| solubility_ph68 | claude_hgb 0.5537 +/- 0.0051 | gnn+pre(patents) 0.5706 +/- 0.0112 | 2.98% | 1.38 | classical |
| ppb_rat | claude_blend 0.5487 +/- 0.0080 | gnn 0.6063 +/- 0.0187 | 9.50% | 2.83 | classical |
| radiative_efficiency | claude_rf 0.0468 +/- 0.0010 | gnn+bdescalars 0.0534 +/- 0.0057 | 12.46% | 1.15 | classical |

n = 4 endpoints. That is not enough to generalise from, and three of the four are
the smallest endpoints in the set, so this is flagged as a direction to finish,
not a finding.

## 2026-12-04 — round 28: cluster-out confirmation of the BDE/DFT arms (time-boxed, ~2 h)

Asked whether the BDE/DFT gains survive cluster-out once the seed spread is
estimated from 5 seeds rather than 3. Wrote only into `confirm28/`; reused
`campaign26/lib26.py` for the Butina partition, fold dealing, pooled loading and
`score26` scoring, and `baseline/run_baseline.parse_arm` for the arm grammar.
New code is `confirm28/run28.py` (same fit as `campaign26/run_gnn.py` but with
an explicit arm set and one CSV per `(unit, arm, seed)`, so a restart loses one
fit instead of a whole unit) and `confirm28/aggregate28.py`.

**Answer: nothing survives.** No BDE or DFT arm clears the noise bar on any
endpoint measured this round, on either seed group, on either tier.

- `solubility_ph68` (the untested big one): `gnn+bde` is the first BDE arm ever
  measured here under cluster-out — MAE 0.3734 ± 0.0106 vs control 0.3740 ±
  0.0069, **+0.16%, 0.05 spread units**; −5.55% on the fluorinated tier. The
  shipped-split +12.5% does not appear. `gnn+pre(patents)` (patents, not BDE,
  3 seeds) is the only arm clearing the bar (+3.50%, 1.59 spread units) and it
  does not replicate on held-back seeds (+0.88%, 0.14).
- `radiative_efficiency` (complete, 5 select + 5 held back, 3 arms): the +7.3%
  does not survive. `gnn+bdescalars` +13.24% select / +7.78% held back;
  `gnn+bde+pre(bde)` +5.18% / +13.15%. Positive in all four cells, but the
  pooled spread exceeds the gap in **every** cell (0.23-0.90 spread units).
  The effect size is real; the noise is the same size. Tightening the spread is
  what killed it, not what rescued it.
- `fraction_unbound`: the +5.0% **reverses**. `gnn+bde+pre(bde)` −3.16% (all
  tier), +0.53% / 0.07 spread units (fluorinated). The old gain came from a
  3-seed control; with 5 seeds the control improved and the arm did not. Nothing
  on this endpoint beats the plain `gnn` control, classical arms included.

**Premise correction:** cluster-out fold 0 had already been run for all 13
feasible endpoints, `solubility_ph68`, `mdr1_efflux`, `hlm_clearance` and
`water_solubility` included. What was missing was arms, not endpoints —
campaign 26 ran only the `gnn` control plus the single best *shipped-split* arm
per endpoint, which for `solubility_ph68` was `gnn+pre(patents)`, so no BDE/DFT
arm had ever been measured there.

**Comparability, stated so it cannot be misread:** published RMSE/R2 in
`baseline/BASELINE_TABLE.csv` were measured by their authors on their own easy
splits and are not movable onto cluster-out. In `confirm28/CONFIRM_TABLE.csv`
they sit only in `published_*_THEIR_SPLIT` columns on rows flagged
`published_OTHER_SPLIT_NOT_COMPARABLE`, and every cluster-out metric column of
such a row reads `NOT_MEASURABLE_ON_THIS_SPLIT` rather than being left blank.
No published-model reproduction exists in the codebase for any endpoint in this
round: `lib/opera_rebuild.py` covers OPERA's physchem endpoints only and has
never been run under cluster-out.

Not reached: `solubility_ph68`'s `gnn+pre(bde)` (its prior best arm — the most
valuable thing left), `gnn+bdescalars`, `gnn+dft`, `gnn+bde+pre(bde)`;
held-back seeds for the new `solubility_ph68` and `fraction_unbound` arms; task C
(`mdr1_efflux`, `hlm_clearance`, `water_solubility`) entirely; a cluster-out
OPERA rebuild. The machine was near 99% CPU throughout and wall-clock per GNN
fit ran 3-5x the fit's own 35-60 s, with GPU util never above ~56% — the limit
was graph construction and scheduling, not the GPU.

Deliverables: `confirm28/CONFIRM_TABLE.csv`, `confirm28/FINDINGS.md`,
per-seed scores and prediction vectors in `confirm28/results/`.
Resumable: every unit skips its own existing CSV.
