#!/usr/bin/env python3
"""
Step 4: frozen DSRP PROMOTE/RETAIN/WAIT decision logic.
Thresholds are source-only and evaluated sequentially from shadow age 2 to K_max.
"""
import numpy as np, pandas as pd

def decide_episode(g, theta_delta, theta_beta, k_max=4):
    g=g.sort_values("shadow_age_blocks")
    g=g[g["shadow_age_blocks"]<=k_max]
    for _,r in g.iterrows():
        fault_disp = r["median_shadow_shift"] >= theta_delta
        fault_slope = r["slope_shadow"] <= theta_beta
        if fault_disp and fault_slope:
            return "RETAIN", int(r["shadow_age_blocks"])
        if (not fault_disp) and (not fault_slope):
            return "PROMOTE", int(r["shadow_age_blocks"])
    return "WAIT", np.nan

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--sequential-states",required=True)
    ap.add_argument("--thresholds",required=True)
    ap.add_argument("--out",default="results/reproduced_step4_decisions.csv")
    ap.add_argument("--k-max",type=int,default=4)
    a=ap.parse_args()
    x=pd.read_csv(a.sequential_states)
    t=pd.read_csv(a.thresholds)
    rows=[]
    for st in sorted(x.station.unique()):
        tr=t[t.heldout_station.eq(st)]
        if len(tr)==0: continue
        td=float(tr.shift_threshold.iloc[0]); tb=float(tr.slope_threshold.iloc[0])
        for eid,g in x[x.station.eq(st)].groupby("episode_id"):
            d,k=decide_episode(g,td,tb,a.k_max)
            label=int(g.label.iloc[0])
            rows.append({"episode_id":eid,"station":st,"label":label,
                         "truth":"RETAIN" if label else "PROMOTE",
                         "final_decision":d,"decision_age_blocks":k})
    pd.DataFrame(rows).to_csv(a.out,index=False)
