# WHY: Summarize comparisons of prebuilt candidates using EXECUTE outputs only.
import numpy as np,json
all_results=json.load(open("/work/sketch_comparison.json"))
for batch in range(5):
    base=np.load(f"/work/pass_{26+2*batch}.npz")
    X=np.load(f"/work/sketch_{batch}.npy")
    T=base["source__outputs"]
    RT=np.sum((X-base["source__decoded"])**2,axis=1)
    r={}
    for pn in [36+batch,41+batch]:
        z=np.load(f"/work/pass_{pn}.npz")
        r.update({k:z[k] for k in z.files})
    for key in r:
        if not key.endswith("__outputs"):continue
        name=key[:-9]
        Y=r[key]
        K=np.sum(np.expm1(T[:,8:]-Y[:,8:])
                 +(Y[:,:8]-T[:,:8])**2*np.exp(-Y[:,8:])
                 +Y[:,8:]-T[:,8:],axis=1)/16
        RS=np.sum((X-r[name+"__decoded"])**2,axis=1)
        all_results.setdefault(name,[]).append(
            dict(batch=batch,K=K.tolist(),delta=(RS-RT).tolist(),RT=RT.tolist()))
rows=[]
for name,batches in all_results.items():
    K=np.concatenate([r["K"] for r in batches])
    delta=np.concatenate([r["delta"] for r in batches])
    RT=np.concatenate([r["RT"] for r in batches])
    rows.append((K.mean(),name,K,delta.mean()/RT.mean()))
for mean,name,K,rec in sorted(rows):
    print(f"{name:32s} mean={mean:.6f} max={K.max():.6f} "
          f"q95={np.quantile(K,.95):.6f} detRec={rec:+.6f}")
    print(" K",np.round(K,5))
json.dump(all_results,open("/work/sketch_comparison_full.json","w"),indent=2)
