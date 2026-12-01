# WHY: Compare algebraic filter contractions with supplied BN arrays.
# This uses no images and computes no per-input activation.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import nnls
w=np.load("/work/source_weights.npz")
V=w["conv6_w"].astype(float)[:,:,:,0]
q=(8-np.abs(np.arange(7)-3))/8
B=np.einsum("oct,t->oc",V,q)
target=w["bn6_mean"]-w["conv6_b"]
g=w["bn5_gamma"].astype(float); b=w["bn5_beta"].astype(float); t=b/g
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
m0=g*phi+b*ndtr(t)
print("Layer-5 scalar BN formula range:",np.quantile(m0,[0,.25,.5,.75,1]))
print("BN6 mean residual of weight contraction:",
      np.sqrt(np.mean((B@m0-target)**2)),"target RMS",np.sqrt(np.mean(target**2)))
mu=np.linalg.solve(B.T@B+0.5*np.eye(128),B.T@target+0.5*m0)
print("Regularized weight-equation solution range",np.quantile(mu,[0,.25,.5,.75,1]),
      "residual RMS",np.sqrt(np.mean((B@mu-target)**2)))
A5=w["conv5_w"].astype(float).reshape(128,-1)
A5/=np.linalg.norm(A5,axis=1)[:,None]
C5=np.clip(A5@A5.T,-1,1)
K5=np.outer(g*ndtr(t),g*ndtr(t))*C5
for p in range(2,25):
    c=g*phi*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p))
    K5+=np.outer(c,c)*C5**p
print("Layer5 polynomial-Gram eigenvalues",np.round(np.linalg.eigvalsh(K5)[-12:],4))
pred=[]; names=[]
for channel_name,channel in [("diagonal",np.diag(np.diag(K5))),("layer5_gram",K5)]:
    for rho in [0,.3,.6,.9,1.]:
        spatial=rho**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
        val=np.zeros(128)
        for row in range(8):
            ids=np.arange(row-3,row+4)
            mask=(ids>=0)&(ids<8)
            a=V[:,:,mask]
            valid=ids[mask]
            ss=spatial[np.ix_(valid,valid)]
            val+=np.einsum("oih,ij,ojk,hk->o",a,channel,a,ss,optimize=True)/8
        pred.append(val);names.append((channel_name,rho))
P=np.array(pred).T
v=w["bn6_var"].astype(float)
for j,name in enumerate(names):
    factor=(P[:,j]@v)/(P[:,j]@P[:,j])
    err=np.sqrt(np.mean((P[:,j]*factor-v)**2))
    corr=np.corrcoef(P[:,j],v)[0,1]
    print(name,"scale",round(factor,4),"RMS",round(err,4),"correlation",round(corr,4))
coef,res=nnls(P,v)
print("NNLS contraction mixture",[(names[i],round(c,4)) for i,c in enumerate(coef) if c>1e-8],
      "RMS",res/np.sqrt(128),"BN var std",v.std())
np.savez("/work/weight_metrics.npz",K5=K5,mu5=mu,mu5_scalar=m0,
         coefficients=coef,contractions=P)
