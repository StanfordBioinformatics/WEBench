# WHY: Analyze saved EXECUTE outputs for the four unchanged angular candidates.
import numpy as np, json
names=["diagonal__head_angular","shrink_diag__head_angular",
       "shrink_smooth__head_angular","smooth_prior__head_angular"]
summary=[]
for dataset, srcpass, offset in [("affine",17,19),("warp",18,20)]:
    X=np.load("/work/"+("affine_probes.npy" if dataset=="affine" else "warp_probes.npy"))
    p=np.load(f"/work/pass_{srcpass}.npz")
    T=p["source__outputs"]; DT=p["source__decoded"]
    rt=np.sum((X-DT)**2,axis=1)
    print("\n",dataset,"source mean-latent reconstruction",rt.mean())
    for j,name in enumerate(names):
        s=np.load(f"/work/pass_{offset+2*j}.npz")
        S=s[name+"__outputs"]; DS=s[name+"__decoded"]
        d=T[:,8:]-S[:,8:]
        K=np.sum(np.expm1(d)-d+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
        rd=np.sum((X-DS)**2,axis=1)-rt
        rec=dict(dataset=dataset,name=name,mean_K=float(K.mean()),max_K=float(K.max()),
                 q95_K=float(np.quantile(K,.95)),
                 decoded_delta_ratio=float(rd.mean()/rt.mean()),
                 decoded_delta_upper=float((rd.mean()+1.96*rd.std(ddof=1)/4)/rt.mean()))
        summary.append(rec)
        print(f'{name:37s} Kmean {K.mean():.6f} Kmax {K.max():.6f}'
              f'  decoded_delta {rec["decoded_delta_ratio"]:+.4%}'
              f'  upper {rec["decoded_delta_upper"]:+.4%}')
json.dump(summary,open("/work/robustness_comparison.json","w"),indent=2)
