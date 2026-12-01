# WHY: Compare weight-only geometries, including spatially pooled filters, without using network behavior.
import numpy as np
S=np.load("/work/source_weights.npz")
F=np.load("/work/folded6.npz")
V=F["w"][...,0]
A=S["fc1_w"].astype(float)
def corr(X):
    X=X.reshape(len(X),-1)
    return (X@X.T)/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
ca=corr(A.T)
ix=np.triu_indices(128,1)
W5=S["conv5_w"].astype(float).reshape(128,-1)
C5=corr(W5)
# PSD weight kernel: linear and quadratic terms of normalized incoming-filter Gram.
C5k=.75*C5+.25*C5**2
d5=np.abs(S["bn5_gamma"]).astype(float)
C5k*=np.outer(d5,d5)
V0=V.sum(axis=2)
for name,C in [
    ("full",np.einsum("ick,jck->ij",V,V)),
    ("vertical_sum",V0@V0.T),
    ("channel_kernel",np.einsum("ick,cd,jdk->ij",V,C5k,V)),
    ("sum_channel_kernel",V0@C5k@V0.T)]:
    G=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
    ev=np.linalg.eigvalsh(G)[::-1]
    print(name,"alignment",np.corrcoef(G[ix],ca[ix])[0,1],
          "variance/rank",[(k,round(ev[:k].sum()/ev.sum(),4)) for k in [10,20,28]],
          "diag range",np.quantile(np.diag(C),[0,.5,1]))
print("vertical DC energy fraction",np.linalg.norm(V0)**2/(7*np.linalg.norm(V)**2))
print("vertical offset correlations")
for d in range(7):
    print(d,np.sum(V[:,:,:7-d]*V[:,:,d:])/np.sqrt(np.sum(V[:,:,:7-d]**2)*np.sum(V[:,:,d:]**2)))
print("gamma6/norm6",np.quantile(S["bn6_gamma"]/np.linalg.norm(V.reshape(128,-1),axis=1),[0,.1,.5,.9,1]))
