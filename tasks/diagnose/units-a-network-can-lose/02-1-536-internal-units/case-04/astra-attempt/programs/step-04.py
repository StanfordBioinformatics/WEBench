# WHY: Analyze symbolic second-layer forms for proportionalities and global bounds.
import numpy as np
from collections import defaultdict,Counter
D=np.load("/work/source_copy.npz"); Q=np.load("/work/canonical.npz")
P=Q["canon"]; C=Q["C"]; F=Q["F"]; lo=D["lo"]; hi=D["hi"]; w=D["W3"].ravel()
def getgroups(M,signed=False):
    gs=defaultdict(list)
    for i,r in enumerate(M):
        ii=np.flatnonzero(r)
        s=r[ii[0]] if len(ii) else 1
        if not signed:s=abs(s)
        gs[tuple(r/s)].append((i,s))
    return gs
M=np.c_[C,F]
for signed in [False,True]:
    gs=getgroups(M,signed)
    dup=[g for g in gs.values() if len(g)>1]
    print("signed",signed,"groups",len(gs),"duplicates",dup)
L=P[:,-1]+np.maximum(P[:,:-1],0)@lo+np.minimum(P[:,:-1],0)@hi
U=P[:,-1]+np.maximum(P[:,:-1],0)@hi+np.minimum(P[:,:-1],0)@lo
FL=F[:,-1]+np.maximum(F[:,:-1],0)@lo+np.minimum(F[:,:-1],0)@hi
FU=F[:,-1]+np.maximum(F[:,:-1],0)@hi+np.minimum(F[:,:-1],0)@lo
Lb=FL+np.minimum(C,0)@U
Ub=FU+np.maximum(C,0)@U
print("interval dead",np.where(Ub<=0)[0].tolist(),"on",np.where(Lb>=0)[0].tolist())
print("C sign rows",Counter(zip((C>0).sum(1),(C<0).sum(1))))
print("highest one-sidedness",sorted([(min(sum(r>0),sum(r<0)),i,int(sum(r>0)),int(sum(r<0)),Lb[i],Ub[i]) for i,r in enumerate(C)])[:40])
# Tangent/secant relaxation: global affine upper/lower functions of x.
alpha=U/(U-L); beta=-L*alpha
# lower ReLU bound selected by larger side, upper secant for positive coefficients
slope=(U>=-L).astype(float)
Cu=np.maximum(C,0)*alpha+np.minimum(C,0)*slope
Cl=np.minimum(C,0)*alpha+np.maximum(C,0)*slope
AFu=F+Cu@P; AFu[:,-1]+=np.maximum(C,0)@beta
AFl=F+Cl@P; AFl[:,-1]+=np.minimum(C,0)@beta
ub=AFu[:,-1]+np.maximum(AFu[:,:-1],0)@hi+np.minimum(AFu[:,:-1],0)@lo
lb=AFl[:,-1]+np.maximum(AFl[:,:-1],0)@lo+np.minimum(AFl[:,:-1],0)@hi
print("relax dead",np.where(ub<=0)[0].tolist(),"on",np.where(lb>=0)[0].tolist())
print("upper bound sorted", sorted(zip(ub,range(768)))[:40])
np.savez("/work/second_bounds.npz",L=L,U=U,Lb=Lb,Ub=Ub,lb=lb,ub=ub)
