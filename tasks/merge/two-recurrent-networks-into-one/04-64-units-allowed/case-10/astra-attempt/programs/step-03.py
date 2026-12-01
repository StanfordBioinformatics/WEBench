# WHY: Analyze reachability and shared linear structure using only weight-derived matrices.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, block_diag
np.set_printoptions(precision=8,suppress=False,linewidth=160)
blocks={}
for p in ["A","B"]:
    d=dict(np.load("/work/"+p+"_blocks.npz"))
    M=d["M"]; U=d["U"][:,np.r_[0:8,23]]; C=d["C"]
    P=solve_discrete_lyapunov(M,U@U.T)
    Q=solve_discrete_lyapunov(M.T,C.T@C)
    ev,vec=np.linalg.eigh(P)
    print(p,"reachability std",np.sqrt(np.maximum(ev[::-1],0)))
    cq=np.linalg.eigh(Q)
    R=vec@np.diag(np.sqrt(np.maximum(ev,0)))
    O=cq[1]@np.diag(np.sqrt(np.maximum(cq[0],0)))
    print(p,"Hankel singular",np.linalg.svd(O.T@R,compute_uv=False))
    vals, vr=np.linalg.eig(M)
    vl=np.linalg.inv(vr)
    print(p,"eigenvalue: input-coupling-norm")
    for i in np.argsort(-np.linalg.norm(vl@U,axis=1)):
        print(vals[i],np.linalg.norm((vl@U)[i]))
    blocks[p]=(M,U,C)
    np.savez("/work/"+p+"_linear.npz",M=M,U=U,C=C,P=P,Q=Q)
M=block_diag(blocks["A"][0],blocks["B"][0])
U=np.concatenate([blocks["A"][1],blocks["B"][1]],axis=0)
C=block_diag(blocks["A"][2],blocks["B"][2])
P=solve_discrete_lyapunov(M,U@U.T)
Q=solve_discrete_lyapunov(M.T,C.T@C)
ev,vec=np.linalg.eigh(P); qv,qvec=np.linalg.eigh(Q)
R=vec@np.diag(np.sqrt(np.maximum(ev,0)))
O=qvec@np.diag(np.sqrt(np.maximum(qv,0)))
print("JOINT reachable std",np.sqrt(np.maximum(ev[::-1],0)))
print("JOINT Hankel singular",np.linalg.svd(O.T@R,compute_uv=False))
np.savez("/work/joint_linear.npz",M=M,U=U,C=C,P=P,Q=Q)
