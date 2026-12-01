# WHY: Test for a class-dependent low-rank drift using cross-layer weight products and weight-only least squares.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
B0=np.load("/work/calibration.npz")["B0"]
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8]); cats=np.array([0,1,3,6]); match=np.array([8,4,8,4,8,4])
classes=np.r_[rem,cats]; rho=.4; noise=.3
Bm=(B+B0)/2
qall=softmax(10*B0,axis=0); q=qall[classes].T
d=np.concatenate([Bm[match]-Bm[rem],rho*(Bm[cats]-Bm[tar].mean(0))],axis=0).T
m=(q*d).sum(1); s=(q*d*d).sum(1); den=np.sqrt(m*m+noise*s+1e-12)
raw=m/den
strength=B0.std(0)-B0.std(0).mean()
X=np.c_[np.ones(128),raw,strength]
t=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]; tau=t[1]
drift=tau*raw
tb=np.linalg.lstsq(X,b,rcond=None)[0]
print("Shared-model coefficients (intercept, drift, strength)",t)
print("Bias coefficients",tb,"bias/weight drift ratio",tb[1]/tau)
print("Shared drift mean/std/range",drift.mean(),drift.std(),drift.min(),drift.max())
# Class-feature association here is strictly a product of two weight matrices.
Bc=B0-B0.mean(0)
Ac=A-A.mean(1,keepdims=True)
C=Bc@Ac
C/=np.sqrt(np.mean(C*C))
Cc=C[classes]
L=tau*noise*q*(s[:,None]*d-m[:,None]*d*d)/(den[:,None]**3)
D=L@Cc
print("Variable drift RMS at unit coefficient",np.sqrt(np.mean(D*D)),"rank",np.linalg.matrix_rank(D))
for label,H in [
    ("B0,constant,strength",np.c_[np.ones(128),B0.T,strength]),
    ("B0,constant,strength,shared",np.c_[np.ones(128),B0.T,strength,raw]),
    ("B0,constant,strength,shared,B0^2",np.c_[np.ones(128),B0.T,strength,raw,(B0*B0).T]),
]:
    u,sv,_=np.linalg.svd(H,full_matrices=False)
    Q=u[:,sv>sv[0]*1e-10]
    project=lambda Z: Z-Q@(Q.T@Z)
    PA=project(A-drift[:,None]); PD=project(D)
    eta=np.sum(PA*PD)/np.sum(PD*PD)
    sigma=np.sqrt(np.sum((PA-eta*PD)**2)/(128*(128-Q.shape[1])-1))
    se=sigma/np.linalg.norm(PD)
    print(label,"nuisance rank",Q.shape[1],"eta",eta,"approx SE",se,
          "PD RMS",np.sqrt(np.mean(PD*PD)),"residual SD",sigma)
    # A second estimate uses input-column centering to exclude the common drift exactly.
    PAC=project(Ac)
    print(" centered eta",np.sum(PAC*PD)/np.sum(PD*PD))
print("D singular values",np.linalg.svd(D,compute_uv=False)[:12])
np.savez("/work/first_layer_model.npz",drift=drift,raw=raw,tau=tau,bias_tau=tb[1],L=L,C=Cc,D=D,
         shared_coefficients=t,bias_coefficients=tb)
