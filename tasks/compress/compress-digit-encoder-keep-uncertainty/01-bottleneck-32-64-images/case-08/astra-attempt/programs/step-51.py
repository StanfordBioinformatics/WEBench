# WHY: Compare already-built candidates using saved EXECUTE outputs; no network
# execution, weight fitting, or candidate modification occurs in this block.
import numpy as np, json
X = np.load("/work/probes.npy")
p = [np.load(f"/work/pass_{i}.npz") for i in range(23,29)]
T = np.concatenate([v["source__outputs"] for v in p])
DT = np.concatenate([v["source__decoded"] for v in p])
np.savez("/work/probe_source_results.npz",outputs=T,decoded=DT)
mapping = {"mix50_03":range(29,35), "mix50_15":range(35,41), "mix50_35":range(41,47)}
records = []
for name, passes in mapping.items():
    p = [np.load(f"/work/pass_{i}.npz") for i in passes]
    S = np.concatenate([v[name+"__outputs"] for v in p])
    DS = np.concatenate([v[name+"__decoded"] for v in p])
    dl = S[:,8:]-T[:,8:]
    K = np.sum(np.expm1(-dl)+dl+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    rt = np.sum((X-DT)**2,axis=1)
    dr = np.sum((X-DS)**2,axis=1)-rt
    # This is latent-distribution distance, not decoder evaluation.
    latent_w2 = np.sum((S[:,:8]-T[:,:8])**2+
                        (np.exp(S[:,8:]/2)-np.exp(T[:,8:]/2))**2,axis=1)
    for label, sl in [("shifts",slice(0,64)),("jitter",slice(64,96)),("all",slice(None))]:
        k,r,z = K[sl],rt[sl],dr[sl]
        rec = dict(name=name,probes=label,n=len(k),meanKL=float(k.mean()),
            meanKL_upper95=float(k.mean()+1.96*k.std(ddof=1)/np.sqrt(len(k))),
            p95KL=float(np.quantile(k,.95)),p97KL=float(np.quantile(k,.97)),
            maxKL=float(k.max()),det_deterioration=float(z.mean()/r.mean()),
            det_upper95=float((z.mean()+1.96*z.std(ddof=1)/np.sqrt(len(k)))/r.mean()),
            latent_w2_mean=float(latent_w2[sl].mean()))
        records.append(rec)
        print(rec)
    np.savez(f"/work/{name}_probe_results.npz",outputs=S,decoded=DS,K=K,det_delta=dr)
json.dump(records,open("/work/comparison_probes.json","w"),indent=2)
