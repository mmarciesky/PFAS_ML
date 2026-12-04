import pandas as pd
d = pd.read_csv('DFT_CEILING.csv')
print("tracks:", d.track.unique(), "| subsets:", d.subset.unique(), "| models:", d.model.unique())
print("arms:", sorted(d.arm.unique()))
print("endpoints:", d.endpoint.nunique(), sorted(d.endpoint.unique()))
print("seed_groups:", d.seed_group.unique())
print()
# best arm per endpoint on each track, by delta_mae_pct (negative = helped)
for tr in d.track.unique():
    for ss in d.subset.unique():
        s = d[(d.track == tr) & (d.subset == ss)]
        if s.empty: continue
        print("=" * 90)
        print(f"TRACK={tr}  SUBSET={ss}  rows={len(s)}")
        b = s.loc[s.groupby('endpoint').delta_mae_pct.idxmin()]
        cols = ['endpoint','arm','n','mae_control','mae_arm','delta_mae_pct','mae_pooled_sd_pct','mae_exceeds_spread','r2_control','r2_arm']
        print(b[cols].sort_values('delta_mae_pct').to_string(index=False))
        print(f"  helped (delta<0): {(b.delta_mae_pct<0).sum()}/{len(b)}   exceeds spread: {int(b.mae_exceeds_spread.sum())}")
