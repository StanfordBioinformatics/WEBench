# WHY: Compare already-built candidates using saved EXECUTE outputs; no network evaluation or fitting.
import numpy as np
A=np.load("/work/source_arrays.npz")
res={}
for i in (1,2,3):
    res.update(dict(np.load(f"/work/pass_{i}.npz")))
T=res["source__outputs"]
X=A["X_cal"]
Rt=np.sum((X-res["source__decoded"])**2,axis=1)
print("source means:\n",T[:,:8])
print("source logvars:\n",T[:,8:])
print("source mean-latent reconstruction losses:",Rt)
print("source active hidden counts:",(res["source__hidden"]>0).sum(axis=1))
for key in res:
    if key.endswith("__outputs") and not key.startswith("source__"):
        name=key.split("__")[0]
        S=res[key]
        dm=S[:,:8]-T[:,:8]
        dl=S[:,8:]-T[:,8:]
        K=np.mean(np.exp(-dl)+dm**2*np.exp(-S[:,8:])-1+dl,axis=1)/2
        Rs=np.sum((X-res[name+"__decoded"])**2,axis=1)
        Hd=res[name+"__hidden"]-res["source__hidden"]
        print(name, "\n  K:",K,"mean",K.mean(),"max",K.max(),
              "\n  deterministic reconstruction relative change:",(Rs-Rt).mean()/Rt.mean(),
              "\n  mean RMSE:",np.sqrt(np.mean(dm**2)),
              "logvar RMSE:",np.sqrt(np.mean(dl**2)),
              "hidden RMSE:",np.sqrt(np.mean(Hd**2)))
