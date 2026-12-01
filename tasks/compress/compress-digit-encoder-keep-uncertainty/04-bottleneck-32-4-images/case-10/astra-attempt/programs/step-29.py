# WHY: Summarize saved EXECUTE results for the fixed candidate set, without changing weights.
import numpy as np, json
names=["source","spatial_svd","decoder_svd","hybrid_svd","hybrid_diagonal",
       "hybrid_half_heads","hybrid_marginal_heads","hybrid_joint_heads",
       "hybrid_joint_mean","spatial_joint_mean"]
results={}
for j,name in enumerate(names):
    a=np.load(f"/work/pass_{4+2*j}.npz")
    b=np.load(f"/work/pass_{5+2*j}.npz")
    results[name]={key:np.concatenate([a[name+"__"+key],b[name+"__"+key]])
                   for key in ["outputs","decoded"]}
X=np.load("/work/mild.npy")
T=results["source"]["outputs"]
Rt=np.sum((X-results["source"]["decoded"])**2,axis=1)
print("Source deterministic reconstruction mean:",Rt.mean())
summary={}
for name in names[1:]:
    S=results[name]["outputs"]
    dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
    K=np.mean(np.exp(-dl)+dm**2*np.exp(-S[:,8:])-1+dl,axis=1)/2
    Rs=np.sum((X-results[name]["decoded"])**2,axis=1)
    change=(Rs-Rt).mean()/Rt.mean()
    print(name,"K mean/p95/max",K.mean(),np.quantile(K,.95),K.max(),
          "deterministic reconstruction change",change)
    print("  K means by transformation:",K.reshape(8,4).mean(axis=1))
    summary[name]={"Kmean":float(K.mean()),"Kp95":float(np.quantile(K,.95)),
                   "Kmax":float(K.max()),"reconstruction_proxy":float(change)}
np.savez("/work/mild_results.npz",
         **{n+"__"+k:v for n,rr in results.items() for k,v in rr.items()})
json.dump(summary,open("/work/mild_summary.json","w"),indent=2)
