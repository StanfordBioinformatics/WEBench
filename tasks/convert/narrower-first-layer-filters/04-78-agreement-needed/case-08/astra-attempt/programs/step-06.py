# WHY: Construct and compare analytic kernel reductions under weight-only metrics.
# No images, activations, or network outputs are used.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/inferred_metrics.npz")
G=np.load("/work/padding_geometry.npz")
w=D["conv1_w"]; b=D["conv1_b"]; wf=w.reshape(32,45)
Cs=M["C_0.04"]; K=M["K_0.04"]; mask=G["mask"]; pos=G["pos"]
keep=np.flatnonzero(np.abs(pos[:,1])<=1)
J=np.concatenate([15*c+keep for c in range(3)])
A=np.zeros((27,3))
for c in range(3):
    A[c*9:(c+1)*9,c]=1
d=w.sum(axis=(2,3))

def qnorm(U,C):
    return np.einsum("oi,ij,oj->o",U,C,U)

def construct(Cs_used):
    C=np.kron(K,Cs_used)
    Ct=C[np.ix_(J,J)]
    R=wf@C[:,J]
    P=np.linalg.solve(Ct,R.T).T
    H=np.linalg.solve(Ct,A)
    F=A.T@H
    B0=d@np.linalg.solve(F,H.T)
    Pdc=P+(d-P@A)@np.linalg.solve(F,H.T)
    T=Pdc-B0
    ns=qnorm(wf,C); n0=qnorm(B0,Ct); nt=qnorm(T,Ct)
    if np.any(ns<=n0):
        print("Nonpositive norm budget:",np.where(ns<=n0)[0])
    scale=np.sqrt(np.maximum(ns-n0,0)/nt)
    Pnorm=B0+scale[:,None]*T
    return Pdc,Pnorm,scale

crop=w[:,:,:,1:4].copy()
fold=crop.copy()
fold[:,:,:,0]+=w[:,:,:,0]
fold[:,:,:,2]+=w[:,:,:,4]
candidates={"crop":crop.reshape(32,27),"fold":fold.reshape(32,27)}
for lam in [0.,0.5,1.]:
    Cp=Cs*((1-lam)+lam*mask)
    p,pn,scale=construct(Cp)
    key=str(lam)
    candidates["project_"+key]=p
    candidates["norm_"+key]=pn
    np.savez("/work/candidate_norm_"+key+".npz",
             conv1_w=pn.reshape(32,3,3,3).astype(np.float64),
             conv1_b=b.astype(np.float64))
    print("\nPadding weight",lam,"contrast norm scales:",np.round(scale,3))
    print("Maximum DC error:",np.max(np.abs(pn@A-d)))

for metricname,Cmetric in [("interior",np.kron(K,Cs)),
                           ("padded",np.kron(K,Cs*mask))]:
    ns=qnorm(wf,Cmetric)
    print("\nEvaluation in",metricname,"kernel metric")
    for name,p in candidates.items():
        full=np.zeros_like(wf); full[:,J]=p
        nt=qnorm(full,Cmetric)
        cross=np.einsum("oi,ij,oj->o",wf,Cmetric,full)
        err=qnorm(wf-full,Cmetric)/ns
        cos=cross/np.sqrt(ns*nt)
        print(name,"mean rel squared error",round(err.mean(),4),
              "mean cosine",round(cos.mean(),4),
              "norm ratio range",np.round([np.sqrt(nt/ns).min(),np.sqrt(nt/ns).max()],3))
    p=candidates["norm_0.5"]
    full=np.zeros_like(wf); full[:,J]=p
    cos=np.einsum("oi,ij,oj->o",wf,Cmetric,full)/np.sqrt(ns*qnorm(full,Cmetric))
    print("Per-filter cosines for norm_0.5:",np.round(cos,4))
print("\nMinimum-metric DC stencil (interior):")
Ct=Cs[np.ix_(keep,keep)]
base=np.linalg.solve(Ct,np.ones(9)); base/=base.sum()
print(np.round(base.reshape(3,3),4))
