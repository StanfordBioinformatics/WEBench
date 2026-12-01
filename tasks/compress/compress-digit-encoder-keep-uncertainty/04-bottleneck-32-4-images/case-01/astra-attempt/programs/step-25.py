# WHY: Analyze saved EXECUTE results and compare already-built candidates.
# This block does not evaluate any network or fit any weights.
import numpy as np
names=["plain","moment_input","moment_heads","spatial_angular",
       "spatial_decoder","spatial_meanexact"]
def read(name, passes, suffix):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+suffix]
                           for p in passes],axis=0)
T=read("source",[1,2,3],"outputs")
DT=read("source",[1,2,3],"decoded")
X=np.concatenate([np.load(f"/work/probes_{i}.npy") for i in range(3)])
Rt=np.sum((X-DT)**2,axis=1)
groups={"calibration":slice(0,4),"structured":slice(4,32),
        "stress":slice(32,48),"all":slice(0,48)}
print("Source calibration means:\n",T[:4,:8])
print("Source calibration log variances:\n",T[:4,8:])
for group,sl in groups.items():
    print("Source",group,"mean deterministic reconstruction loss",Rt[sl].mean())
metrics={}
for idx,name in enumerate(names):
    ps=list(range(4+3*idx,7+3*idx))
    S=read(name,ps,"outputs")
    DS=read(name,ps,"decoded")
    dm=S[:,:8]-T[:,:8]
    dl=S[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dm**2*np.exp(-S[:,8:])+dl,axis=1)/16
    Rs=np.sum((X-DS)**2,axis=1)
    Delta=Rs-Rt
    shared_latent_mse=np.sum(dm**2+(np.exp(S[:,8:]/2)-np.exp(T[:,8:]/2))**2,axis=1)
    metrics[name]={"K":K,"delta_deterministic":Delta,
                   "shared_latent_mse":shared_latent_mse}
    print("\n",name)
    print("  calibration K:",K[:4])
    for group,sl in groups.items():
        k=K[sl]; delta=Delta[sl]
        print(" ",group,
              "K mean / p95 / max",k.mean(),np.quantile(k,.95),k.max(),
              "deterministic relative change",delta.mean()/Rt[sl].mean(),
              "latent coupled MSE",shared_latent_mse[sl].mean())
np.savez("/work/comparison.npz",
         **{name+"__"+key:val for name,v in metrics.items() for key,val in v.items()})
