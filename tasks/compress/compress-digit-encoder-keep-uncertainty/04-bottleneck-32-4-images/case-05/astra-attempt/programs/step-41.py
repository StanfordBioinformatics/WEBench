# WHY: Compare already-built candidates using saved EXECUTE results only.
import numpy as np,json
all_results={}
for batch in range(5):
    r={}
    for pn in [26+2*batch,27+2*batch]:
        z=np.load(f"/work/pass_{pn}.npz")
        r.update({k:z[k] for k in z.files})
    X=np.load(f"/work/sketch_{batch}.npy")
    T=r["source__outputs"]
    RT=np.sum((X-r["source__decoded"])**2,axis=1)
    for key in r:
        if not key.endswith("__outputs") or key=="source__outputs": continue
        name=key[:-9]
        Y=r[key]
        K=np.sum(np.expm1(T[:,8:]-Y[:,8:])
                 +(Y[:,:8]-T[:,:8])**2*np.exp(-Y[:,8:])
                 +Y[:,8:]-T[:,8:],axis=1)/16
        RS=np.sum((X-r[name+"__decoded"])**2,axis=1)
        all_results.setdefault(name,[]).append(
            dict(batch=batch,K=K.tolist(),delta=(RS-RT).tolist(),RT=RT.tolist(),
                 mu_squared_error=np.sum((Y[:,:8]-T[:,:8])**2,axis=1).tolist()))
for name,rows in all_results.items():
    K=np.concatenate([r["K"] for r in rows])
    delta=np.concatenate([r["delta"] for r in rows])
    RT=np.concatenate([r["RT"] for r in rows])
    print(name,"mean",round(K.mean(),6),"max",round(K.max(),6),
          "95%",round(np.quantile(K,.95),6),
          "detRec",round(delta.mean()/RT.mean(),6),
          "\n K",np.round(K,5))
json.dump(all_results,open("/work/sketch_comparison.json","w"),indent=2)
