# WHY: Compare weight-only models of shared drift, including the classifier's class-common component.
import numpy as np
D=np.load("/work/source_weights.npz"); H=np.load("/work/geometry.npz")
A=D["fc1_w"]; B=D["fc2_w"]; q=H["q"]
r=A.sum(1); m=B.mean(0); d=q@B
mask=np.ones(128,dtype=bool); mask[[47,108,123]]=False
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("trimmed correlation [r, meanB, qB]")
print(np.corrcoef(np.array([r,m,d])[:,mask]))
models={}
for name,X in [
    ("mean-only",np.c_[np.ones(128),m]),
    ("row-sum-and-mean",np.c_[np.ones(128),r,m]),
    ("row-sum-and-mean-and-bias",np.c_[np.ones(128),r,m,D["fc1_b"]]),
    ("row-sum-and-mean-trimmed",np.c_[np.ones(128),r,m])]:
    sel=mask if name.endswith("trimmed") else np.ones(128,dtype=bool)
    coef=np.linalg.lstsq(X[sel],d[sel],rcond=None)[0]
    residual=d-X@coef
    models[name]=X@coef
    print("\n",name,"coef",coef,"norm residual",np.linalg.norm(residual),
          "trim std",residual[mask].std())
    print("special column residuals",residual[[47,108,123]])
    print("row-sum-bin residual means",[residual[mask&(r>=lo)&(r<hi)].mean() for lo,hi in [(-10,-2),(-2,0),(0,2),(2,10)]])
    print("q residual fc1 gain",np.linalg.norm(residual@A))
    print("residual quantiles",np.quantile(residual,[0,.1,.25,.5,.75,.9,1]))
# Contrast each model's inferred drift with the earlier fit.
old=np.load("/work/repair_candidates_weights.npz")["drift"]
for name,dhat in models.items():
    print("distance to previous drift:",name,np.linalg.norm(dhat-old))
np.savez("/work/drift_models.npz",**models)
