#!/usr/bin/env python3
"""
Step 3: summarize post-quarantine shadow evidence.
Consumes block-level shadow trajectories produced by paper4_step0_quarantine_logging.py
and reports the two frozen DSRP cues:
  1) median normalized shadow-reference displacement
  2) temporal slope of shadow diagnostic evidence
"""
from pathlib import Path
import numpy as np, pandas as pd

def slope(y):
    y=np.asarray(y,float); x=np.arange(len(y),dtype=float); m=np.isfinite(y)
    return float(np.polyfit(x[m],y[m],1)[0]) if m.sum()>=2 else np.nan

def extract(df,label):
    rows=[]
    for sid,g in df[df["in_episode"]==True].groupby("scenario_id",sort=False):
        s=g[g["shadow_age_blocks"]>0].sort_values("block").head(6)
        if len(s)<2: continue
        rows.append({
            "episode_id":sid,
            "station":s["station"].iloc[0],
            "scenario":s["scenario_type"].iloc[0],
            "label":label,
            "semantic_label":"PERSISTENT_FAULT" if label else "BENIGN_REGIME",
            "family":s["family"].iloc[0] if "family" in s.columns else "",
            "n_shadow_blocks":len(s),
            "median_shadow_shift":float(np.nanmedian(s["shadow_reference_shift"])),
            "slope_shadow":slope(s["S_shadow"]),
            "median_gap":float(np.nanmedian(s["current_shadow_gap"])),
        })
    return rows

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--benign-trajectories",required=True)
    ap.add_argument("--fault-trajectories",required=True)
    ap.add_argument("--out",default="results/step3_shadow_episode_features.csv")
    a=ap.parse_args()
    b=pd.read_csv(a.benign_trajectories)
    f=pd.read_csv(a.fault_trajectories)
    out=pd.DataFrame(extract(b,0)+extract(f,1))
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.out,index=False)
