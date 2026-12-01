# WHY: Compute reachability and matching of linear subsystems from weights, not network trajectories.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
s=np.load("/work/structure.npz")
np.set_printoptions(precision=9,suppress=True,linewidth=160)
out={}
for name in ["A","B","joint"]:
    if name=="joint":
        L=block_diag(s["A_L"],s["B_L"])
        G=np.vstack([np.c_[s[x+"_B"],s[x+"_b"]] for x in ["A","B"]])
        C=block_diag(s["A_C"],s["B_C"])
    else:
        L=s[name+"_L"]; G=np.c_[s[name+"_B"],s[name+"_b"]]; C=s[name+"_C"]
    P=solve_discrete_lyapunov(L,G@G.T)
    P=(P+P.T)/2
    vals,U=np.linalg.eigh(P)
    ix=np.argsort(vals)[::-1]; vals=vals[ix]; U=U[:,ix]
    print("\n",name,"sqrt reachable Gramian eig",np.sqrt(np.maximum(vals,0)))
    # A weight-based Krylov matrix provides a second diagnostic of controllability.
    powers=[G]
    for i in range(1,64): powers.append(L@powers[-1])
    K=np.concatenate(powers,axis=1)
    UK,sk,_=np.linalg.svd(K,full_matrices=False)
    print("K singular",sk)
    print("input residual after16/20/24",[(d,np.linalg.norm(G-UK[:,:d]@(UK[:,:d].T@G))) for d in [16,20,24]])
    print("invariance residual",[(d,np.linalg.norm(L@UK[:,:d]-UK[:,:d]@(UK[:,:d].T@L@UK[:,:d]))) for d in [16,20,24]])
    out[name+"_L"]=L;out[name+"_G"]=G;out[name+"_C"]=C
    out[name+"_U"]=UK;out[name+"_sk"]=sk
np.savez("/work/reachable.npz",**out)
