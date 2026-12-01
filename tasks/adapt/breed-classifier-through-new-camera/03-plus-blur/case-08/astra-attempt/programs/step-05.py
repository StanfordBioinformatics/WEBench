# WHY: Estimate a smooth spatial metric from dispersion of folded weight norms.
# All objectives use supplied weight coefficients; there are no image examples,
# logits, or hidden activations.
import numpy as np
from scipy.optimize import nnls
w=np.asarray(W["conv1_w"]).reshape(32,3,15)
N=64
freq=np.pi*np.arange(N)/(N-1)
V=np.cos(np.outer(np.arange(N),freq))
V/=np.sqrt(np.sum(V*V,axis=0,keepdims=True))
def sg(offsets):
    ss=[]
    for d in offsets:
        ii=2*np.arange(32)+d
        ss.append(V[np.clip(ii,0,N-1)]*((ii>=0)&(ii<N))[:,None])
    return np.einsum("apk,bpk->abk",np.stack(ss),np.stack(ss))
Y,X=sg(np.arange(-1,2)),sg(np.arange(-2,3))
def gram(S):
    return np.einsum("abk,kl,cdl->acbd",Y,S,X,optimize=True).reshape(15,15)/1024
kk=np.arange(N)
rad2=kk[:,None]**2+kk[None,:]**2
omega2=freq[:,None]**2+freq[None,:]**2
records=[]
for alpha in np.arange(1.5,3.51,.1):
    for sigma in np.arange(0,1.01,.1):
        S=(1+rad2)**(-alpha/2)*np.exp(-sigma**2*omega2)
        S*=N*N/S.sum()
        G=gram(S)
        H=np.einsum("oci,ij,odj->ocd",w,G,w)
        F=np.column_stack((H.sum((1,2)),np.diagonal(H,axis1=1,axis2=2)))
        coef,res=nnls(F,np.ones(32))
        records.append((res/np.sqrt(32),alpha,sigma,*coef))
records=np.asarray(records)
print("Best coefficient-norm metrics (RMS, exponent, smoothness, covariance coefficients)")
for r in records[np.argsort(records[:,0])[:15]]:
    print(np.round(r,6))
print("Best by fixed smoothness")
for sigma in (0,.3,.5,.7,1.0):
    rows=records[np.isclose(records[:,2],sigma)]
    print(np.round(rows[np.argmin(rows[:,0])],6))
print("conv2 column norms",
      np.round(np.sqrt(np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3))),3))
np.save("/work/norm_metric_grid.npy",records)
