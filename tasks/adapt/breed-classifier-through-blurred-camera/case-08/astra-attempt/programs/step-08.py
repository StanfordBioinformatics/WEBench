# WHY: Analyze position-dependent norms and errors of linear convolution-weight operators, including reflection and zero padding.
import numpy as np
d=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metric.npz")
S=np.load("/work/stage1_design.npz")["S"]
K=d["conv1_w"].reshape(32,3,15)
V=np.load("/work/stage1_hp_norm.npz")["conv1_w"].reshape(32,3,15)
B=m["B"]
N=64
delta=np.arange(N)[:,None]-np.arange(N)[None,:]
def posgram(A,offs):
    ind=2*np.arange(32)[None,:]+np.asarray(offs)[:,None]
    mask=(ind>=0)&(ind<N)
    j=np.clip(ind,0,N-1)
    return A[j[:,None,:],j[None,:,:]]*mask[:,None,:]*mask[None,:,:]
gram0=np.einsum("oci,cd,odj->oij",K,S,K,optimize=True)
gram1=np.einsum("oci,cd,odj->oij",V,S,V,optimize=True)
gramc=np.einsum("oci,cd,odj->oij",V,S,K,optimize=True)
E0=np.zeros((32,32,32)); E1=E0.copy(); EC=E0.copy()
for ell,weight in zip(m["scales"],m["weights"]):
    C=np.exp(-.5*(delta/ell)**2)
    for target,A,H in [(E0,C,gram0),(E1,B@C@B.T,gram1),(EC,B@C,gramc)]:
        Y=posgram(A,[-1,0,1])
        X=posgram(A,[-2,-1,0,1,2])
        M=np.einsum("abp,cdq->pqacbd",Y,X).reshape(32,32,15,15)
        target+=weight*np.einsum("oij,pqij->opq",H,M,optimize=True)
for p,q in [(0,0),(0,16),(16,0),(16,16),(16,31),(31,16),(31,31)]:
    norm=np.sqrt(E1[:,p,q]/E0[:,p,q])
    err=np.sqrt(np.maximum(E0[:,p,q]+E1[:,p,q]-2*EC[:,p,q],0)/E0[:,p,q])
    print("position",(p,q),"aggregate norm ratio",round(float(np.sqrt(E1[:,p,q].sum()/E0[:,p,q].sum())),3),
          "max channel ratio",round(float(norm.max()),3),
          "aggregate relative error",round(float(np.sqrt(np.sum(E0[:,p,q]*err**2)/E0[:,p,q].sum())),3))
print("Per-channel largest position norm ratios:")
print(np.round(np.sqrt(E1/E0).max((1,2)),3))
np.savez("/work/stage1_position_norms.npz",source=E0,corrected=E1,cross=EC)
