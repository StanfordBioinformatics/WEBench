# WHY: Examine numeric precision of supplied arrays and edit deltas, rather than inferring provenance from reconstructed-head rounding alone.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
A,B,D1,D2=[H[k] for k in ["A","B","D1","D2"]]
def err(x):
    y=x.astype(np.float32)
    ulp=np.abs(np.spacing(y)).astype(np.float64)
    e=np.abs(x-y.astype(np.float64))/ulp
    return np.median(e),np.quantile(e,.99),np.max(np.abs(x-y))
for name,x in [("sourceA",A),("sourceB",B),("refD2",R["R2"]),("c0baseD2",D2[0]/.8)]:
    print(name,err(x))
for j in [0,1,3,4,6,7,8,9]:
    print(j,"factor precisions",[err(W[f"cand{j}_{s}"])[:2] for s in ["U1","V1","U2","V2"]])
    V=W[f"cand{j}_V2"]
    print("V orthogonality",np.linalg.norm(V.T@V-np.diag(np.diag(V.T@V))))
for j,d in [(0,D2[0]),(1,D2[1]),(4,D2[4]),(27,np.load("/work/base27_B.npy")-B)]:
    scores=[]
    for s in np.arange(.05,2.0001,.0025):
        e=err(d/s)[0]
        scores.append((e,float(s)))
    print("delta lattice scale minima",j,sorted(scores)[:8])
