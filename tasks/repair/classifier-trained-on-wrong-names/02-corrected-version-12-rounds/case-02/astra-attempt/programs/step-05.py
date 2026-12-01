# WHY: Compare weight-space decompositions of the fault; no inputs, activations, or outputs are used.
import numpy as np
z=np.load("/work/weights.npz"); A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
D=np.array([0,3,4,5,7,8,9,10,11]); T=np.array([1,2,6])
m=A.mean(1); c=B.mean(0)
d=B[T].mean(0)-B[D].mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for desc, X in [
    ("common fc2", np.c_[np.ones(128),c]),
    ("common fc2, fc1 mean",np.c_[np.ones(128),c,m]),
    ("common fc2, fc1 mean, bias",np.c_[np.ones(128),c,m,a]),
    ("common fc2, positive fc1 mean",np.c_[np.ones(128),c,np.maximum(m+.015,0)]),
]:
    co=np.linalg.lstsq(X,d,rcond=None)[0]
    p=X@co; e=d-p
    print(desc,"coeff",co,"residual norm",np.linalg.norm(e),"prediction range",p.min(),p.max(),
          "residual x fc1 norm",np.linalg.norm(e@A),"rowmean product",np.mean(e@A))
    print("residual feature61/114",e[[61,114]], "pos/neg counts",sum(e>0),sum(e<0))
    Br=B.copy(); Br[T]-=p
    Br-=Br.mean(0)
    print("centered row norms",np.linalg.norm(Br,axis=1))
    print("centered row sums",Br.sum(1))
    print("within-group norms",[np.linalg.norm(Br[g]-Br[g].mean(0),axis=1).round(4).tolist()
                                 for g in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]])
print("fc1 rowmean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("common fc2 and mean correlations",np.corrcoef([d,c,m,a]))
