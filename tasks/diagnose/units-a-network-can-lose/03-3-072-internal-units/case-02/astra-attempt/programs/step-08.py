# WHY: Eliminate deletion sets that cannot preserve a certified output kink on a full activation region, using exact integer algebra.
from pathlib import Path
p=Path("/work/region_tools.py")
p.write_text(p.read_text()+r'''
def kink_candidates(H,Q,j):
    # Project affine forms modulo the source kink hyperplane Q[j].
    p=int(np.argmax(np.abs(Q[j,:12])))
    q=Q[j]
    PH=q[p]*H-H[:,p,None]*q
    T=q[p]*Q-Q[:,p,None]*q
    assert 2*int(np.max(np.abs(q)))*int(np.max(np.abs(Q))) < 2**62
    assert int(np.max(np.abs(PH)))*int(np.max(np.abs(V128))) < 2**62
    single=np.zeros(n,dtype=bool)
    pairs=np.zeros((n,n),dtype=bool)
    matching_rows=[]
    for k in range(n):
        B=V128[k,:,None]*PH
        hit=np.all(B==T[k],axis=1)
        single |= hit
        table={}
        for i,row in enumerate(B):
            key=row.tobytes()
            if key in table: table[key].append(i)
            else: table[key]=[i]
        complements=T[k]-B
        count=0
        for inds in table.values():
            other=table.get(complements[inds[0]].tobytes())
            if other is not None and inds[0]<=other[0]:
                pairs[np.ix_(inds,other)]=True
                pairs[np.ix_(other,inds)]=True
                count+=len(inds)*len(other)
        if count or hit.any(): matching_rows.append((k,int(hit.sum()),count))
    np.fill_diagonal(pairs,False)
    return single,pairs,matching_rows
''')
import numpy as np, sys,time
sys.path.insert(0,"/work")
from region_tools import *
rr=np.load("/work/region_0.npz"); t=time.time()
single,pairs,rows=kink_candidates(rr["H"],rr["Q"],int(rr["kink"]))
print("elapsed",time.time()-t,"possible first singles",single.sum(),"possible first pairs",pairs.sum()//2)
print("matching modified second rows",rows)
print("exact known pair survives",pairs[1173,1292])
# A positive lower bound and a unique affine form rule out every same-layer
# pair for that second-layer unit on this region.
known_live2=rr["lower"]>1e-7
np.savez("/work/candidates.npz",single=single,pairs=pairs,live2=known_live2,covered1=rr["active"],regions=np.array([0]))
