# WHY: Build padded convolution weight Gram blocks and BN-derived centring summaries.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.optimize import lsq_linear
D=np.load("/work/source_weights.npz")
M=np.load("/work/metrics.npz")
w=D["conv6_w"].astype(float).reshape(128,128,7)
std=np.sqrt(D["bn6_var"].astype(float)+1e-5)
wn=w/std[:,None,None]
valid=M["valid"]
mean0=M["mean5"]
coeff=np.einsum("ick,k->ic",w,np.diag(valid))
target=D["bn6_mean"].astype(float)-D["conv6_b"]
reg=.02
A=np.vstack([coeff/std[:,None],np.sqrt(reg)*np.diag(1/mean0)])
y=np.r_[target/std,np.sqrt(reg)*np.ones(128)]
res=lsq_linear(A,y,bounds=(0,np.inf),tol=1e-12)
mu=res.x
print("Stationary mean constraint RMS: prior, regularised",
      np.sqrt(np.mean(((coeff@mean0-target)/std)**2)),
      np.sqrt(np.mean(((coeff@mu-target)/std)**2)))
print("Mean adjustment quantiles",np.quantile(mu/mean0,[0,.1,.5,.9,1]))
# Mean-profile coefficients; their spatial average is zero by construction.
profile=np.zeros((128,8))
for h in range(8):
    keep=(h+np.arange(7)-3>=0)&(h+np.arange(7)-3<8)
    profile[:,h]=np.einsum("ick,c->i",wn[:,:,keep],mu)
profile-=profile.mean(axis=1,keepdims=True)
profile_var=np.mean(profile**2,axis=1)
print("Normalised positional-mean variance",np.quantile(profile_var,[0,.25,.5,.75,1]))
# Explicit padded filter operators, not activations: [height, output, input-channel, input-height].
P=np.zeros((8,128,128,8))
for h in range(8):
    for k in range(7):
        p=h+k-3
        if 0<=p<8: P[h,:,:,p]=wn[:,:,k]
rho=float(M["rho"])
S=rho**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
C=M["C5"]
PC=np.einsum("hicp,cd,pq->hidq",P,C,S,optimize=True).reshape(8,128,1024)
Pf=P.reshape(8,128,1024)
Gcov=np.einsum("hid,qjd->hqij",PC,Pf,optimize=True)
Graw=np.einsum("hid,qjd->hqij",Pf,Pf,optimize=True)
def normalise(G):
    dv=np.mean(np.stack([np.diag(G[h,h]) for h in range(8)]),axis=0)
    scale=np.sqrt(np.maximum(1-profile_var,.1)/dv)
    return G*scale[None,None,:,None]*scale[None,None,None,:]
G=.8*normalise(Gcov)+.2*normalise(Graw)
Gbar=sum(G[h,h] for h in range(8))/8+profile@profile.T/8
ev,Q=np.linalg.eigh(Gbar)
root=(Q*np.sqrt(np.maximum(ev,1e-10))[None,:])@Q.T
invroot=(Q*(1/np.sqrt(np.maximum(ev,1e-10)))[None,:])@Q.T
# Remaining horizontal pooling factor, after explicitly handling vertical positions.
old=np.load("/work/tensor_setup.npz")
lam=old["lam"]**(1/3)
np.savez("/work/pooled_setup.npz",G=G,Gbar=Gbar,root=root,invroot=invroot,
         profile=profile,lam=lam,mu=mu)
print("Padded Gram shape",G.shape,"global variance range",np.diag(Gbar).min(),np.diag(Gbar).max())
print("Horizontal tensor factors",lam)
