#!/usr/bin/env python3
"""Step 7: compute safety/plasticity metrics from final episode decisions."""
import pandas as pd
def summarize(g):
    ben=g[g.label.eq(0)]; fault=g[g.label.eq(1)]
    P=(ben.final_decision=="PROMOTE").mean()
    S=1-(fault.final_decision=="PROMOTE").mean()
    H=2*P*S/(P+S) if (P+S)>0 else 0.0
    return P,S,H

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--decisions",required=True)
    a=ap.parse_args()
    d=pd.read_csv(a.decisions)
    P,S,H=summarize(d[d.station.isin(["S2","S3"])])
    print(f"P_R={P:.6f} S_R={S:.6f} H_SP={H:.6f}")
