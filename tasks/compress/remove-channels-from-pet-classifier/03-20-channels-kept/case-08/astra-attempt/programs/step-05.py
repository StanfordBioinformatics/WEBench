# WHY: Construct a filter metric from convolution weights and stored BN constants, including padding.
# This uses only weight-array equations, not network execution or measured activations.
import numpy as np
from scipy.optimize import lsq_linear, minimize_scalar
D=np.load("/work/folded.npz"); B=np.load("/work/bn_moments.npz"); O=np.load("/work/objective_weights.npz")
E=O["E"]; base=O["basebias"]
S=np.load("/work/metric_conv5_gram.npz")["S"]
# Solve a regularized linear equation between conv6 and BN6 weight arrays.
counts=np.array([5,6,7,8,7,6,5],float)/8
M=np.einsum("ick,k->ic",E,counts)
prior=B["mu5"]
reg=0.08
R=np.diag(1/np.sqrt(B["v5"]))
res=lsq_linear(np.r_[M,np.sqrt(reg)*R],np.r_[-base,np.sqrt(reg)*R@prior],
               bounds=(0,np.inf),tol=1e-11,max_iter=200)
mu=res.x
offset=[]
Em=np.zeros((8,128,8,128))
for r in range(8):
    for k in range(7):
        u=r+k-3
        if 0<=u<8: Em[r,:,u,:]=E[:,:,k]
    offset.append(Em[r].sum(1)@mu)
offset=np.array(offset); offset-=offset.mean(0)
vmean=np.mean(offset**2,axis=0)
print("BN-mean equation RMS: prior, calibrated",
      np.sqrt(np.mean((M@prior+base)**2)),np.sqrt(np.mean((M@mu+base)**2)))
print("mu coefficient quantiles",np.quantile(mu,[0,.1,.5,.9,1]))
print("padding offset variance quantiles",np.quantile(vmean,[0,.25,.5,.75,1]))
target=np.maximum(1-vmean,0.2)
# Scalar spatial metric is chosen by a weight/BN variance equation.
cross=np.einsum("rick,kl,rjdl->rijcd",Em,S,Em,optimize=True) if False else None
# per-source, per-input-row covariance contractions
diagcross=np.einsum("ricd,de,rihe->ich",Em,S,Em,optimize=True)/8
dist=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
def vv(rho): return np.einsum("ich,ch->i",diagcross,rho**dist)
def loss(rho): return np.mean((np.log(np.maximum(vv(rho),1e-8))-np.log(target))**2)
opt=minimize_scalar(loss,bounds=(0,0.95),method="bounded",options={"xatol":1e-10})
rho=float(opt.x)
T=rho**dist
G=np.einsum("ricd,ch,de,sjhe->rsij",Em,T,S,Em,optimize=True)
raw=np.einsum("rrii->i",G)/8
scale=np.sqrt(target/raw)
G*=scale[None,None,:,None]*scale[None,None,None,:]
Q=np.einsum("rrij->ij",G)/8+offset.T@offset/8
Q=(Q+Q.T)/2
L=np.linalg.cholesky(Q+1e-9*np.eye(128))
Li=np.linalg.inv(L)
P=G@Li.T
J=Li@P
dw=offset@Li.T
print("spatial metric rho",rho,"log variance residual",loss(rho))
print("uncorrected variance quantiles",np.quantile(raw,[0,.25,.5,.75,1]))
print("correction scales",np.quantile(scale,[0,.25,.5,.75,1]))
print("Q eigenvalue range",np.linalg.eigvalsh(Q)[[0,-1]])
print("Q diagonal range",np.diag(Q).min(),np.diag(Q).max())
# A fixed separable horizontal metric; derived from the same spatial correlation.
horizontal=np.array([np.mean((rho**dist)**n) for n in range(1,9)])
np.savez("/work/field_metric.npz",G=G,Q=Q,L=L,Li=Li,P=P,J=J,
         offset=offset,dw=dw,horizontal=horizontal,rho=rho,mu5=mu)
