# WHY: Analyze saved EXECUTE outputs for the fixed candidates; no networks are
# evaluated here and no candidate parameters are changed.
import numpy as np, json
names=["decoder_balanced","decoder_linear","robust_balanced"]
X=np.load("/work/stress_inputs.npy")
labels=np.load("/work/stress_labels.npy")
allout={}
for name in ["source"]+names:
    for kind in ["outputs","decoded"]:
        allout[name+"__"+kind]=np.concatenate([
            np.load(f"/work/pass_{p}.npz")[name+"__"+kind]
            for p in range(5,23)])
T=allout["source__outputs"]
D=allout["source__decoded"]
base=np.sum((X-D)**2,axis=1)
report={}
for name in names:
    S=allout[name+"__outputs"]
    dm=S[:,:8]-T[:,:8]
    dl=S[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dl+dm*dm*np.exp(-S[:,8:]),axis=1)/16
    dr=np.sum((X-allout[name+"__decoded"])**2,axis=1)-base
    print("\n",name)
    report[name]={}
    for group,ix in [("all",np.arange(72)),("transformed",np.arange(32)),
                     ("drawn",np.arange(32,72))]:
        k=K[ix]
        vals=dict(mean_kl=float(k.mean()),p95_kl=float(np.quantile(k,.95)),
                  max_kl=float(k.max()),mu_rmse=float(np.sqrt(np.mean(dm[ix]**2))),
                  deterministic_recon_ratio=float(dr[ix].mean()/base[ix].mean()),
                  deterministic_recon_upper=float((dr[ix].mean()+1.96*dr[ix].std(ddof=1)/np.sqrt(len(ix)))/base[ix].mean()))
        report[name][group]=vals
        print(group,vals)
    print("Largest K:",[(str(labels[j]),round(float(K[j]),6))
                        for j in np.argsort(K)[-6:][::-1]])
    print("Mean absolute logvar error:",np.mean(np.abs(dl)))
np.savez("/work/stress_results.npz",**allout)
with open("/work/stress_comparison.json","w") as f:
    json.dump(report,f,indent=2)
