# WHY: Search for disguised second-layer cancellations using weight-space row similarities and exact linear dependencies.
import numpy as np
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz")
C=D["W2"]; v=D["W3"].ravel()
P=np.c_[Q["F"],Q["E"]]
for name,R in [("raw",np.c_[C,D["b2"]]),("canonical_F",Q["F"]),("canonical_full",P)]:
    norm=np.linalg.norm(R,axis=1)
    sim=(R@R.T)/(norm[:,None]*norm[None,:])
    np.fill_diagonal(sim,0)
    flat=np.argsort(sim.ravel())[-50:][::-1]
    seen=set(); print(name,"closest")
    for ix in flat:
        i,k=divmod(int(ix),768)
        if i>k or (i,k) in seen: continue
        seen.add((i,k))
        ratio=R[i]@R[k]/(R[k]@R[k])
        diff=R[i]-ratio*R[k]
        print(i,k,"cos",sim[i,k],"ratio",ratio,"residual",np.linalg.norm(diff),"v",v[[i,k]].tolist())
u,sv,vh=np.linalg.svd(C,full_matrices=False)
for k in [-1,-2,-3]:
    inds=np.argsort(abs(u[:,k]))[-20:][::-1]
    print("left sv",sv[k],[(int(i),float(u[i,k])) for i in inds])
    inds=np.argsort(abs(vh[k]))[-10:][::-1]
    print("right",[(int(i),float(vh[k,i])) for i in inds])
