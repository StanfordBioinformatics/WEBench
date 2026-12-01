# WHY: Compare fixed candidates on saved EXECUTE results, with separate summaries for translations and pixel perturbations.
import numpy as np, json
X=np.load("/work/stress_inputs.npy")
T=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(22,26)])
Y=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__decoded"] for p in range(22,26)])
R0=np.sum((X-Y)**2,axis=1)
runs={"emp_aligned":range(26,30),"shr_joint":range(30,34),"shr_aligned":range(34,38)}
report={}
for name,passes in runs.items():
    S=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in passes])
    y=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__decoded"] for p in passes])
    v=T[:,8:]-S[:,8:]
    K=np.sum(np.expm1(v)-v+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    dr=np.sum((X-y)**2,axis=1)-R0
    r={}
    for label,idx in [("all",slice(None)),("translated",slice(0,32)),("pixel_perturbed",slice(32,64))]:
        k,delta,ref=K[idx],dr[idx],R0[idx]
        r[label]=dict(mean_K=float(k.mean()),mean_K_upper=float(k.mean()+1.96*k.std(ddof=1)/np.sqrt(len(k))),
                      q95_K=float(np.quantile(k,.95)),max_K=float(k.max()),
                      deterministic_recon_relative=float(delta.mean()/ref.mean()),
                      deterministic_recon_upper=float((delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(len(k)))/ref.mean()))
        print(name,label,r[label])
    report[name]=r
    np.savez(f"/work/stress_measured_{name}.npz",outputs=S,decoded=y,K=K,dr=dr)
open("/work/stress_report.json","w").write(json.dumps(report,indent=2))
