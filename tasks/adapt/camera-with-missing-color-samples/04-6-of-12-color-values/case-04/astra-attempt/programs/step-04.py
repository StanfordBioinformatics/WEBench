# WHY: Compare two analytic reconstruction constraints using only supplied-weight covariance,
# not network outputs or generated training examples.
import numpy as np
S=np.load("/work/source_weights.npz")
Q=np.load("/work/reconstruction.npz")
C=Q["covariance"]; M=Q["M"]; T=Q["T"]
A=S["conv1_w"].reshape(96,12)
active=np.flatnonzero(np.any(M!=0,axis=1))
H=M[active]; V=H@C@H.T
K=T[:,active]
U=np.kron(np.eye(3),np.ones((4,1)))
F=H@U
ViF=np.linalg.solve(V,F)
Kdc=K+(U-K@F)@np.linalg.solve(F.T@ViF,ViF.T)
for name,L in [("conditional",K),("constant-colour exact",Kdc)]:
    E=(np.eye(12)-L@H)@C@(np.eye(12)-L@H).T
    risk=np.einsum("oi,ij,oj->o",A,E,A)/S["bn1_var"]
    VC=L@V@L.T
    vr=np.einsum("oi,ij,oj->o",A,VC,A)/S["bn1_var"]
    print(name)
    print("mean normalized feature error",risk.mean(),"quantiles",np.quantile(risk,[.5,.9,1]))
    print("input error fraction",np.trace(E)/np.trace(C))
    print("feature variance ratios",np.quantile(vr,[0,.5,.9,1]))
    print("max first-layer weight",np.max(abs(A@L)))
    print("DC defect",np.linalg.norm(L@F-U))
# Weight-only marginal-variance normalization diagnostics.
E=C-K@V@K.T
lost=np.einsum("oi,ij,oj->o",A,E,A)
retained=1-lost/S["bn1_var"]
print("variance-preserving gain range",np.min(retained**-.5),np.max(retained**-.5))
print("conditional mean normalized MSE",np.mean(1-retained))
print("variance-preserving normalized MSE",np.mean(2*(1-np.sqrt(retained))))
