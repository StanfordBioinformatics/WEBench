# WHY: Fit relationships among supplied weights and biases only, to isolate unusual conv4 bias/kernel-sum residuals.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); q=np.load("/work/linear_descriptors.npz")
M=q["M"]; b=z["conv4_b"]
dirs=np.load("/work/directions.npz")
Ds={k:dirs[k]-dirs[k].mean(0) for k in ["linear","posconv6"]}
Ds={k:d/np.linalg.norm(d,axis=1,keepdims=True) for k,d in Ds.items()}
ones=np.ones(96)
group=np.repeat(np.eye(4),24,axis=0)
row_norm=np.linalg.norm(z["conv4_w"].reshape(96,-1),axis=1)
models={}
X=np.c_[ones,-M.sum(1)]
coef=np.linalg.lstsq(X,b,rcond=None)[0]
models["global"]=b-X@coef
print("global intercept, estimated mean",coef, "resid std",models["global"].std())
X=np.c_[group,-M.sum(1)[:,None]*group]
coef=np.linalg.lstsq(X,b,rcond=None)[0]
models["group"]=b-X@coef
print("group intercepts, means",coef,"resid std",models["group"].std())
X=np.c_[ones,row_norm,-M.sum(1)]
coef=np.linalg.lstsq(X,b,rcond=None)[0]
models["rownorm"]=b-X@coef
print("rownorm",coef,"resid std",models["rownorm"].std())
for lam in [1.,3.,10.,30.,100.]:
    # Bias/kernel fitting with a shared mean plus channel deviations.
    X=np.c_[ones,-M.sum(1),-M]
    penalty=np.zeros((96,98)); penalty[:,2:]=np.eye(96)*np.sqrt(lam)
    coef=np.linalg.lstsq(np.r_[X,penalty],np.r_[b,np.zeros(96)],rcond=None)[0]
    r=b-X@coef
    models[f"ridge{lam}"]=r
    print("ridge",lam,"common intercept,mean",coef[:2],
          "mean deviations std",coef[2:].std(),"resid std",r.std())
print("\nclass scores on bias/kernel residuals")
print("linear",list(models))
for j in range(16):
    print(j," ".join(f"{Ds['linear'][j]@r:8.3f}" for r in models.values()))
print("posconv6")
for j in range(16):
    print(j," ".join(f"{Ds['posconv6'][j]@r:8.3f}" for r in models.values()))
print("\nOther layers' analogous scalar weight relationships")
for l in [2,3,5,6]:
    a=z[f"conv{l}_w"].sum((1,2,3)); bb=z[f"conv{l}_b"]
    X=np.c_[np.ones(len(bb)),-a]
    co=np.linalg.lstsq(X,bb,rcond=None)[0]
    print(l,"intercept and mean",co,"resid std",(bb-X@co).std(),
          "bias/rowsum corr",np.corrcoef(a,bb)[0,1])
np.savez("/work/bias_residuals.npz",**models)
