# WHY: Summarize only saved EXECUTE measurements for the existing candidates.
import numpy as np, json
from pathlib import Path
X=np.load("/work/broad.npy")
T=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in [25,26,27]])
D=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__decoded"] for i in [25,26,27]])
base=np.sum((X-D)**2,axis=1)
saved={"source__outputs":T,"source__decoded":D}
names=["smooth_correlated","blend_correlated","cal_correlated","decoder_correlated"]
summary=[]
for n in names:
    S=np.concatenate([np.load(f"/work/pass_{i}.npz")[n+"__outputs"] for i in range(28,37)])
    G=np.concatenate([np.load(f"/work/pass_{i}.npz")[n+"__decoded"] for i in range(28,37)])
    saved[n+"__outputs"]=S; saved[n+"__decoded"]=G
    dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dm**2*np.exp(-S[:,8:])+dl,axis=1)/16
    delta=np.sum((X-G)**2,axis=1)-base
    print("\n",n)
    for label,sl in [("strokes",slice(0,20)),("moment_random",slice(20,36)),("combined",slice(None))]:
        k=K[sl]; dd=delta[sl]
        report=dict(name=n,set=label,mean_K=float(k.mean()),p95_K=float(np.quantile(k,.95)),
                    max_K=float(k.max()),decoded_relative_delta=float(dd.mean()/base[sl].mean()))
        summary.append(report)
        print(report)
    print("stroke K by digit pair:",np.round(K[:20].reshape(10,2).mean(axis=1),5))
np.savez("/work/broad_results.npz",**saved)
Path("/work/broad_summary.json").write_text(json.dumps(summary,indent=2))
