# WHY: Compare reconstructed weight tensors with the float32 lattice to identify saved-weight rollback components and edit strengths.
import numpy as np
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B,As,Bs,D1,D2=[H[k] for k in ["A","B","As","Bs","D1","D2"]]
np.set_printoptions(precision=6,suppress=True)
def lattice_error(x):
    y=x.astype(np.float32)
    ulp=np.abs(np.spacing(y)).astype(np.float64)
    return np.quantile(np.abs(x-y.astype(np.float64))/ulp,[.1,.5,.9,.99]),np.max(np.abs(x-y.astype(np.float64)))
print("B reference lattice",lattice_error(R["BH"]))
print("A reference lattice",lattice_error(R["AH"]))
for j,s in [(0,.8),(1,.825),(2,1),(4,1),(7,1),(8,.97),(9,1)]:
    print("B underlying",j,s,lattice_error(B+D2[j]/s))
# Undo the row mixing and bias changes previously established algebraically.
Bbase=Bs[2].copy()
Bbase[0,-1]-=2.55
np.save("/work/base27_B.npy",Bbase)
for j,d in [(0,D2[0]),(1,D2[1]),(4,D2[4]),(27,Bbase-B)]:
    scores=[]
    for s in np.arange(.05,2.0001,.0025):
        x=B+d/s
        y=x.astype(np.float32)
        ulp=np.abs(np.spacing(y)).astype(np.float64)
        err=np.abs(x-y.astype(np.float64))/ulp
        scores.append((np.median(err),float(s)))
    print("lattice scale minima",j,sorted(scores)[:12])
print("base27 lattice",lattice_error(Bbase))
