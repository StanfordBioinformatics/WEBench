# WHY: Compute box interval bounds and exact proportional weight signatures to expose possible silent mechanisms.
import numpy as np
from collections import defaultdict,Counter
D=np.load("/work/weights.npz")
A,b,C,d,v,lo,hi=[D[k] for k in ["W1","b1","W2","b2","W3","lo","hi"]]
v=v.ravel()
L=b+(np.maximum(A,0)*lo+np.minimum(A,0)*hi).sum(1)
U=b+(np.maximum(A,0)*hi+np.minimum(A,0)*lo).sum(1)
hl=np.maximum(L,0); hu=np.maximum(U,0)
l2=d+np.maximum(C,0)@hl+np.minimum(C,0)@hu
u2=d+np.maximum(C,0)@hu+np.minimum(C,0)@hl
print("L1 dead",np.flatnonzero(U<=0).tolist())
print("L1 always on",np.flatnonzero(L>=0).tolist())
print("L1 crossing",sum((L<0)&(U>0)), "bound ranges",L.min(),L.max(),U.min(),U.max())
print("L2 interval dead",np.flatnonzero(u2<=0).tolist())
print("L2 interval on",np.flatnonzero(l2>=0).tolist())
print("L2 ranges",l2.min(),l2.max(),u2.min(),u2.max())
def groups(R):
    dd=defaultdict(list)
    for i,r in enumerate(R):
        nz=np.flatnonzero(r)
        if len(nz):
            q=r/abs(r[nz[0]])
            dd[q.tobytes()].append(i)
        else: dd[b'zero'].append(i)
    return [g for g in dd.values() if len(g)>1]
print("L1 positive proportional affine rows",groups(np.c_[A,b]))
print("L2 positive proportional affine rows",groups(np.c_[C,d]))
print("L2 positive proportional weighted rows",groups(np.c_[C,d]*v[:,None]))
print("L1 column norms min",sorted([(int(i),float(n)) for i,n in enumerate(np.linalg.norm(C,axis=0))],key=lambda z:z[1])[:30])
print("b2 extreme", sorted(enumerate(d),key=lambda z:z[1])[:15],sorted(enumerate(d),key=lambda z:-z[1])[:15])
np.savez("/work/bounds.npz",L=L,U=U,hl=hl,hu=hu,l2=l2,u2=u2)
