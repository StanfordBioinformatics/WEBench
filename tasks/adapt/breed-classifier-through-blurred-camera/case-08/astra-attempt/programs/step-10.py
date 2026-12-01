# WHY: Inspect spatially resolved operator norms/errors for the padding-constrained design, without evaluating a network.
import numpy as np
d=np.load("/work/source_weights.npz"); m=np.load("/work/operator_metric.npz")
S=np.load("/work/stage1_design.npz")["S"]
K=d["conv1_w"].reshape(32,3,15)
V=np.load("/work/stage1_constrained_norm.npz")["conv1_w"].reshape(32,3,15)
B=m["B"];N=64
delta=np.arange(N)[:,None]-np.arange(N)[None,:]
def posgram(A,offs):
    idx=2*np.arange(32)[None,:]+np.array(offs)[:,None]
    valid=(idx>=0)&(idx<N); j=np.clip(idx,0,N-1)
    return A[j[:,None,:],j[None,:,:]]*valid[:,None,:]*valid[None,:,:]
H0=np.einsum("oci,cd,odj->oij",K,S,K,optimize=True)
H1=np.einsum("oci,cd,odj->oij",V,S,V,optimize=True)
HC=np.einsum("oci,cd,odj->oij",V,S,K,optimize=True)
E0=np.zeros((32,32,32));E1=E0.copy();EC=E0.copy()
for ell,wt in zip(m["scales"],m["weights"]):
    C=np.exp(-.5*(delta/ell)**2)
    for target,A,H in [(E0,C,H0),(E1,B@C@B.T,H1),(EC,B@C,HC)]:
        Y=posgram(A,[-1,0,1]);X=posgram(A,[-2,-1,0,1,2])
        M=np.einsum("abp,cdq->pqacbd",Y,X).reshape(32,32,15,15)
        target+=wt*np.einsum("oij,pqij->opq",H,M,optimize=True)
for p,q in [(0,0),(0,16),(16,0),(16,16),(16,31),(31,16),(31,31)]:
    ratios=np.sqrt(E1[:,p,q]/E0[:,p,q])
    relerr=np.sqrt(max(0,(E0[:,p,q]+E1[:,p,q]-2*EC[:,p,q]).sum())/E0[:,p,q].sum())
    print((p,q),"aggregate norm ratio",round(float(np.sqrt(E1[:,p,q].sum()/E0[:,p,q].sum())),3),
          "max channel ratio",round(float(ratios.max()),3),
          "relative operator error",round(float(relerr),3))
print("max position ratios per channel:",np.round(np.sqrt(E1/E0).max((1,2)),3))
np.savez("/work/constrained_position_norms.npz",source=E0,corrected=E1,cross=EC)
