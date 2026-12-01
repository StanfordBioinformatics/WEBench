# WHY: Compare fixed candidates on saved procedural EXECUTE outputs; no network evaluation or fitting.
import numpy as np, json
names=["source","hybrid_joint_heads","hybrid_joint_mean","spatial_joint_mean"]
results={}
for j,name in enumerate(names):
    batches=[np.load(f"/work/pass_{32+4*j+k}.npz") for k in range(4)]
    results[name]={key:np.concatenate([batch[name+"__"+key] for batch in batches])
                   for key in ["outputs","decoded"]}
X=np.load("/work/procedural.npy"); T=results["source"]["outputs"]
Rt=np.sum((X-results["source"]["decoded"])**2,axis=1)
print("Source mean deterministic reconstruction loss:",Rt.mean())
summary={}
for name in names[1:]:
    S=results[name]["outputs"]
    dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
    K=np.mean(np.exp(-dl)+dm**2*np.exp(-S[:,8:])-1+dl,axis=1)/2
    Rs=np.sum((X-results[name]["decoded"])**2,axis=1)
    diff=Rs-Rt
    print(name)
    print("  K mean, p95, max:",K.mean(),np.quantile(K,.95),K.max())
    print("  K quantiles:",np.quantile(K,[.1,.25,.5,.75,.9,.95,.97,1.]))
    print("  K mean by stroke shape:",[float(K[np.arange(64)%10==i].mean()) for i in range(10)])
    print("  Deterministic reconstruction relative change:",diff.mean()/Rt.mean())
    print("  Mean/logvar RMSE:",np.sqrt(np.mean(dm**2)),np.sqrt(np.mean(dl**2)))
    summary[name]={"Kmean":float(K.mean()),"Kp95":float(np.quantile(K,.95)),
                  "Kmax":float(K.max()),"reconstruction_proxy":float(diff.mean()/Rt.mean())}
np.savez("/work/procedural_results.npz",
         **{n+"__"+k:v for n,rr in results.items() for k,v in rr.items()})
json.dump(summary,open("/work/procedural_summary.json","w"),indent=2)
