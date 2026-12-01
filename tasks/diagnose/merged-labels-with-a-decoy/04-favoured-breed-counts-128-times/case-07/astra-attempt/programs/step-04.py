# WHY: Least-squares alignment between weight tensors is allowed and can expose coherent fine-tuning directions.
import numpy as np
D=np.load("/work/weights.npz"); F=D["fc1_w"]; A=D["fc2_w"]; c=D["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
X=np.c_[np.ones(128),A.T]
for name,t in [("fc1 row mean",F.mean(axis=1)),("fc1 bias",c),
               ("fc1 positive mean",np.maximum(F,0).mean(axis=1)),
               ("fc1 negative mean",np.minimum(F,0).mean(axis=1))]:
    beta=np.linalg.lstsq(X,t,rcond=None)[0]
    resid=t-X@beta
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-13))
    print(name)
    print("intercept",beta[0],"R2",1-np.var(resid)/np.var(t))
    print("class coefficient standard_error")
    print(np.c_[np.arange(12),beta[1:],se[1:]])
print("A @ F, per-row mean / norm")
P=A@F
print(np.c_[np.arange(12), P.mean(axis=1),np.linalg.norm(P,axis=1)])
print("Singular values of centered fc1")
Fc=F-F.mean(axis=0)
u,s,vt=np.linalg.svd(Fc,full_matrices=False)
print(s[:20])
print("fc2 alignment with top fc1 left singular vectors")
print(A@u[:,:8])
print("top left singular vectors' correlation with fc1 row mean")
print(u[:,:8].T@F.mean(axis=1))
