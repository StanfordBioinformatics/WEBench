# WHY: Analyze filter moments and analytic covariance-weighted norms, using weights only.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]
y,x=np.mgrid[-1:2,-2:3]
lum=w.sum(axis=1)
dc=w.sum(axis=(2,3))
mx=(lum*x).sum(axis=(1,2))
my=(lum*y).sum(axis=(1,2))
c2=np.linalg.norm(z["conv2_w"],axis=(0,2,3)) if False else np.sqrt((z["conv2_w"]**2).sum(axis=(0,2,3)))
coef=np.linalg.lstsq(np.c_[np.ones(32),-dc],b,rcond=None)[0]
print("Common folded-bias fit [offset, inferred RGB means]:",coef)
print("Bias residual RMS:",np.sqrt(np.mean((b-np.c_[np.ones(32),-dc]@coef)**2)))
print("filter | norm | luminance DC | x moment | y moment | chromatic norm | conv2 column norm")
for i in range(32):
    chrom=w[i]-w[i].mean(axis=0,keepdims=True)
    print(i, *np.round([np.linalg.norm(w[i]),dc[i].sum(),mx[i],my[i],np.linalg.norm(chrom),c2[i]],3))
coords=np.c_[y.ravel(),x.ravel()]
dist=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1)
L=np.ones((3,3))/3
C=np.eye(3)-L
wf=w.reshape(32,45)
print("\nIllustrative stationary-prior filter standard deviations:")
for beta in [0.5,1.0,1.5]:
    spatial=np.exp(-(dist/8)**beta)
    cov=np.kron(2.7*L+0.15*C, spatial)
    std=np.sqrt(np.einsum("ij,jk,ik->i",wf,cov,wf))
    print("beta",beta,np.round(std,3),"log spread",np.std(np.log(std)))
print("\nLuminance-only highpass shape spectra, weight-only:")
edge=np.where((np.linalg.norm(dc,axis=1)<0.7)&(np.linalg.norm(w.reshape(32,-1),axis=1)>0.8))[0]
print("Near-zero-DC filter indices:",edge)
for beta in [.25,.5,.75,1,1.25,1.5,1.75]:
    v=-np.einsum("ij,jk,ik->i",lum.reshape(32,15),dist**beta,lum.reshape(32,15))
    ve=np.maximum(v[edge],1e-12)
    print(beta, "relative std",np.round(np.sqrt(ve/np.exp(np.mean(np.log(ve)))),2),
          "log spread",round(np.std(np.log(ve))/2,4))
