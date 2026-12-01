# WHY: Analyze saved EXECUTE results for fixed candidates; no network evaluation or fitting.
import numpy as np, json
from pathlib import Path
X=np.load("/work/stress.npy")
T=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in [7,8]])
D=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__decoded"] for i in [7,8]])
base=np.sum((X-D)**2,axis=1)
groups=[
(["blend_correlated","support_correlated","smooth_correlated","cal_correlated"],range(9,17)),
(["marginal_correlated","decoder_correlated","blend_independent","blend_dominant"],range(17,25))]
saved={"source__outputs":T,"source__decoded":D}
summary=[]
print("Source deterministic squared errors: mean",base.mean(),"range",base.min(),base.max())
for names,passes in groups:
    for n in names:
        S=np.concatenate([np.load(f"/work/pass_{i}.npz")[n+"__outputs"] for i in passes])
        G=np.concatenate([np.load(f"/work/pass_{i}.npz")[n+"__decoded"] for i in passes])
        saved[n+"__outputs"]=S; saved[n+"__decoded"]=G
        dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
        K=np.sum(np.expm1(-dl)+dm**2*np.exp(-S[:,8:])+dl,axis=1)/16
        delta=np.sum((X-G)**2,axis=1)-base
        print(f"\n{n}: mean_K={K.mean():.6f}, p95_K={np.quantile(K,.95):.6f}, max_K={K.max():.6f}")
        print("  K by base image:",np.round(K.reshape(4,8).mean(axis=1),6))
        print("  K by transformation:",np.round(K.reshape(4,8).mean(axis=0),6))
        print("  decoded relative mean delta:",delta.mean()/base.mean())
        print("  decoded absolute delta range:",delta.min(),delta.max())
        summary.append(dict(name=n,mean_K=float(K.mean()),p95_K=float(np.quantile(K,.95)),
                            max_K=float(K.max()),decoded_relative_delta=float(delta.mean()/base.mean())))
np.savez("/work/stress_results.npz",**saved)
Path("/work/stress_summary.json").write_text(json.dumps(summary,indent=2))
