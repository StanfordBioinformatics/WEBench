# WHY: Check exact scalar origins and class-pair alignment from weights; this does not estimate outputs on any input.
import numpy as np
np.set_printoptions(precision=9,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
R2=D2[2]/.85
def qe(x):
    y=x.astype(np.float32).astype(np.float64)
    return np.linalg.norm(x-y)
vals=[]
for s in np.arange(1,2001)/1000:
    vals.append((qe(B+R2/s),s))
print('Best rollback interpolation lattice matches', sorted(vals)[:10])
for s in [.98,.99,1,1.01,1.05,1.1,1.2]:
    print(s,qe(B+R2/s),np.max(np.abs((B+R2/s)-(B+R2/s).astype(np.float32))))
Ref=B+R2/.99
for j in [-1]+list(range(10)):
    bj=B if j==-1 else B+D2[j]
    print('candidate',j)
    for i,k in [(0,10),(4,9),(0,1),(0,3),(2,4),(2,7),(2,9),(5,6),(6,8),(6,11)]:
        x=bj[i,:-1]-bj[k,:-1]; y=Ref[i,:-1]-Ref[k,:-1]
        print((i,k),round(x@y/(np.linalg.norm(x)*np.linalg.norm(y)),4),round(x@y/(y@y),4),end='; ')
    print()
