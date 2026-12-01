# WHY: Construct a weight-space metric and scale estimates from folded parameter relationships.
import numpy as np
from scipy.optimize import nnls
S=np.load("/work/source_weights.npz")
Q=np.load("/work/weight_coordinates.npz")
w=S["conv1_w"]
mu1=Q["shift1"]
beta1=Q["residual1"]
scales=np.maximum((mu1-0.5*beta1)*np.sqrt(2*np.pi),0.15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d2=np.sum((pos[:,None]-pos[None,:])**2,axis=-1)
flat=w.reshape(32,-1)
lengths=[0.35,0.7,1.3,2.5,5.,12.,40.]
colors=[np.ones((3,3)),np.eye(3)]
bases=[]; cols=[]
for ci,C in enumerate(colors):
    for ell in lengths:
        R=np.exp(-d2/(2*ell**2))
        G=np.kron(C,R)
        cols.append(np.einsum("ij,jk,ik->i",flat,G,flat))
        bases.append((ci,ell))
A=np.array(cols).T
# This is a nonnegative decomposition of weight-derived quadratic scales.
pen=0.03*np.linalg.norm(A,axis=0)
coef=nnls(np.vstack([A,np.diag(pen)]),np.r_[scales**2,np.zeros(len(pen))])[0]
G=sum(c*np.kron(colors[ci],np.exp(-d2/(2*ell**2)))
      for c,(ci,ell) in zip(coef,bases))
sig=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",flat,G,flat),1e-12))
corr=flat@G@flat.T/np.outer(sig,sig)
np.fill_diagonal(corr,-1)
print("Metric decomposition:",[(bases[i],round(float(c),5)) for i,c in enumerate(coef) if c>1e-6])
print("Scale reconstruction relative error",np.linalg.norm(sig-scales)/np.linalg.norm(scales))
print("First-layer scales:",np.round(scales,3))
print("Metric nearest-channel correlations:",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
C=sum(c*colors[ci] for c,(ci,ell) in zip(coef,bases))
print("Metric zero-offset colour matrix:",np.round(C,3))
np.savez("/work/kernel_metric.npz",coef=coef,lengths=lengths,scales1=scales,
         gram1=G,metric_sigma1=sig,colors=np.array(colors))
