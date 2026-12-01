# WHY: Analyze the final EXECUTE comparisons, without running any network.
import numpy as np,json
names=["mix_spatial__joint_gates","mix_diag025__joint_gates","mix_spatial__joint_L4"]
summary={n:[] for n in names}
for batch in range(5):
    r=np.load(f"/work/pass_{46+batch}.npz")
    X=np.load(f"/work/affine_{batch}.npy")
    T=r["source__outputs"]
    RT=np.sum((X-r["source__decoded"])**2,axis=1)
    for name in names:
        Y=r[name+"__outputs"]
        K=np.sum(np.expm1(T[:,8:]-Y[:,8:])
                 +(Y[:,:8]-T[:,:8])**2*np.exp(-Y[:,8:])
                 +Y[:,8:]-T[:,8:],axis=1)/16
        RS=np.sum((X-r[name+"__decoded"])**2,axis=1)
        summary[name].append(dict(K=K.tolist(),delta=(RS-RT).tolist(),RT=RT.tolist()))
for name,rows in summary.items():
    K=np.concatenate([r["K"] for r in rows])
    delta=np.concatenate([r["delta"] for r in rows])
    RT=np.concatenate([r["RT"] for r in rows])
    print(name,"mean",K.mean(),"max",K.max(),"q95",np.quantile(K,.95),
          "detRec",delta.mean()/RT.mean(),"\nK",np.round(K,5))
json.dump(summary,open("/work/affine_comparison.json","w"),indent=2)
