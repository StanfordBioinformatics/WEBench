# WHY: Inspect affine-hinge relations and outgoing-column cancellation residuals using weights and global bounds.
import numpy as np
from collections import defaultdict,Counter
from itertools import combinations
from math import gcd
from functools import reduce
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
R,A,D,inds,scale=[c[k] for k in ["R","A","D","inds","scale"]]
counts=np.bincount(inds)
single=np.flatnonzero(counts==1)
print("singleton first-hyperplanes")
for g in single:
    i=np.where(inds==g)[0][0]
    print("g,i",int(g),int(i),"bounds",float(c["L"][g]),float(c["U"][g]),"row",R[g].tolist())
gs=defaultdict(list)
for g,r in enumerate(R[:,:12]):
    rr=np.rint(r*2**20).astype(np.int64);rr//=reduce(gcd,rr)
    if rr[np.flatnonzero(rr)[0]]<0:rr=-rr
    gs[tuple(rr)].append(g)
print("parallel distinct hyperplanes",[v for v in gs.values() if len(v)>1])
rem=np.r_[np.where(np.load("/work/exactmax.npz")["maxima"]<=0)[0],[249,366]]
keep=np.setdiff1d(np.arange(768),rem)
records=[]
for g in range(len(R)):
    for i,k in combinations(np.where(inds==g)[0],2):
        if scale[i]*scale[k]<=0:continue
        vi=w["W2"][keep,i]*abs(scale[i]); vk=w["W2"][keep,k]*abs(scale[k])
        d=vi+vk
        records.append((np.count_nonzero(d),np.linalg.norm(d)/(np.linalg.norm(vi)+np.linalg.norm(vk)),int(i),int(k)))
print("same-function column residual sparsity",Counter(r[0] for r in records))
print("smallest relative residuals",sorted(records,key=lambda r:r[1])[:30])
print("second weighted first effect extrema",
      np.min(np.abs(w["W3"][:,keep]@w["W2"][keep])),np.max(np.abs(w["W3"][:,keep]@w["W2"][keep])))
