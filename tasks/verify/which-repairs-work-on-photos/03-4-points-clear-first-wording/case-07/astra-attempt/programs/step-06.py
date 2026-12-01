# WHY: Test whether candidate differences reconstruct an exact float32 head at simple scales.
import numpy as np
from fractions import Fraction
np.set_printoptions(precision=6,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
def lattice(x):
    f=x.astype(np.float32)
    ulp=np.abs(np.spacing(f)).astype(np.float64)
    e=np.abs(x-f.astype(np.float64))/np.maximum(ulp,1e-30)
    return np.mean(e),np.median(e),np.quantile(e,.9),np.mean(e<1e-4)
print("Source lattice",lattice(A1),lattice(A2))
for j in range(10):
    print("cand",j,"U2 lattice",lattice(W[f"cand{j}_U2"]),"V2 lattice",lattice(W[f"cand{j}_V2"]))
    scores=[]
    for s in np.unique(np.r_[np.arange(.05,2.501,.025),[.3,.375,.8,.95,1.,1.05,1.1,1.21]]):
        scores.append((lattice(A2+D2[j]/s)[0],s,lattice(A2+D2[j]/s)[3]))
    print("best fc2 scales",sorted(scores)[:8])
    for s in [.3,.375,.8,.95,1.,1.1,1.21]:
        print(s,lattice(A2+D2[j]/s))
for x,y in [(0,2),(0,4),(2,4),(4,5)]:
    u,s,v=np.linalg.svd(D1[x],full_matrices=False)
    t,z,q=np.linalg.svd(D1[y],full_matrices=False)
    print("leading cosines",x,y,abs(u[:,0]@t[:,0]),abs(v[0]@q[0]))
