# WHY: Analyze EXECUTE results for the fixed candidate portfolio, without running or fitting networks.
import numpy as np
from pathlib import Path
names=Path("/work/candidate_names.txt").read_text().splitlines()[1:]
allmetrics={}
for setname,start in [("stress_a",12),("stress_b",22)]:
    X=np.load("/work/"+setname+".npy")
    T=np.load(f"/work/pass_{start}.npz")
    t=T["source__outputs"]
    rt=((X-T["source__decoded"])**2).sum(1)
    print("\n",setname,"source deterministic SSE",rt.mean(),
          "logvar range",(t[:,8:].min(),t[:,8:].max()))
    print("candidate        mean_K    p95_K     max_K     deterministic_relative_delta")
    for j,name in enumerate(names,start+1):
        S=np.load(f"/work/pass_{j}.npz")
        s=S[name+"__outputs"]
        dl=s[:,8:]-t[:,8:]
        dm=s[:,:8]-t[:,:8]
        k=(np.expm1(-dl)+dm**2*np.exp(-s[:,8:])+dl).sum(1)/16
        diff=((X-S[name+"__decoded"])**2).sum(1)-rt
        delta=diff.mean()/rt.mean()
        print(f"{name:17s} {k.mean():.6f}  {np.quantile(k,.95):.6f}  {k.max():.6f}    {delta:+.6f}")
        allmetrics[setname+"__"+name+"__K"]=k
        allmetrics[setname+"__"+name+"__detdiff"]=diff
np.savez("/work/stress_metrics.npz",**allmetrics)
