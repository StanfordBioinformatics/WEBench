# WHY: Detect weight-level cancellation candidates and certify global inactivity with LP relaxations.
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
from collections import defaultdict
D=np.load("/work/source_copy.npz"); Q=np.load("/work/canonical.npz"); B=np.load("/work/second_bounds.npz")
P=Q["canon"]; C=Q["C"]; F=Q["F"]; w=D["W3"].ravel()
L=B["L"]; U=B["U"]; n=len(P); alpha=U/(U-L); beta=-L*alpha
# Variables: x and canonical hinge variables t. This is the global triangle relaxation.
Aub=sparse.vstack([
    sparse.hstack([sparse.csr_matrix(P[:,:12]),-sparse.eye(n)]),
    sparse.hstack([-sparse.csr_matrix(alpha[:,None]*P[:,:12]),sparse.eye(n)])
]).tocsr()
bub=np.r_[-P[:,-1],alpha*P[:,-1]+beta]
bounds=list(zip(D["lo"],D["hi"]))+[(0,float(u)) for u in U]
cand=np.flatnonzero((C>0).sum(1)<20)
cert=[]
for j in cand:
    obj=np.r_[F[j,:12],C[j]]
    res=linprog(-obj,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    ub=-res.fun+F[j,-1] if res.success else np.inf
    print("LP upper",j,ub,res.message)
    if ub< -1e-7:cert.append(j)
np.savez("/work/dead2_lp.npz",dead=np.array(cert),candidates=cand)
# Same-orientation first-layer pairs: support of the exact preactivation change.
gp=defaultdict(list)
for i,(g,s) in enumerate(zip(Q["group"],Q["scale"])):
    gp[(g,np.sign(s))].append(i)
firstpairs=[]
for inds in gp.values():
    for z,i in enumerate(inds):
        for j in inds[z+1:]:
            delta=D["W2"][:,i]*abs(Q["scale"][i])+D["W2"][:,j]*abs(Q["scale"][j])
            nz=np.flatnonzero(delta)
            firstpairs.append((len(nz),i,j,nz.tolist()))
print("first pair sparse changes",sorted(firstpairs)[:65])
# A silent second-layer pair must have opposite output signs; inspect weighted-form cancellation.
WC=w[:,None]*C
pairs=[]
for i in range(768):
    js=np.flatnonzero((np.arange(768)>i)&(w*w[i]<0))
    if not len(js):continue
    nn=np.count_nonzero(WC[js]+WC[i],axis=1)
    for j,k in zip(js,nn):
        if k<30:
            deltaF=w[i]*F[i]+w[j]*F[j]
            pairs.append((int(k),i,int(j),float(np.max(abs(deltaF)))))
print("second pair near cancellations",sorted(pairs))
np.savez("/work/candidate_pairs.npz",first=np.array([(a,b,c) for a,b,c,_ in firstpairs]),second=np.array(pairs))
