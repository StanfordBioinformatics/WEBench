# WHY: Use weight-derived Gramians and invariant subspaces to assess linear reducibility.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, schur, block_diag, eigvalsh
D=np.load("/work/derived.npz")
out={}
for p in ["A","B"]:
    F,G,b,O=[D[p+"_"+k] for k in ["F","G","b","O"]]
    J=np.column_stack([G,b])
    P=solve_discrete_lyapunov(F,J@J.T)
    Q=solve_discrete_lyapunov(F.T,O.T@O)
    ev,U=np.linalg.eigh(P)
    ev=ev[::-1]; U=U[:,::-1]
    print(p,"reachability eigenvalues",ev)
    print(p,"observability eigenvalues",np.linalg.eigvalsh(Q)[::-1])
    T,Z,n=schur(F,output="real",sort=lambda re,im: re>0.7)
    L=Z[:,:n]
    print("slow modes",n,"input residual",np.linalg.norm(J-L@(L.T@J))/np.linalg.norm(J),
          "invariant residual",np.linalg.norm(F@L-L@(L.T@F@L)))
    # Spectral projection onto the slow invariant subspace, removing fast modes.
    from scipy.linalg import solve_sylvester
    X=solve_sylvester(T[:n,:n],-T[n:,n:],T[:n,n:])
    E=np.column_stack([np.eye(n),X])@Z.T
    print("spectral projection identity residual",np.linalg.norm(E@L-np.eye(n)))
    out.update({p+"_L":L,p+"_E":E,p+"_Fs":E@F@L,p+"_Js":E@J,
                p+"_Os":O@L,p+"_P":P,p+"_Q":Q})
F=block_diag(D["A_F"],D["B_F"])
J=np.vstack([np.column_stack([D[p+"_G"],D[p+"_b"]]) for p in ["A","B"]])
P=solve_discrete_lyapunov(F,J@J.T)
ev,U=np.linalg.eigh(P)
print("joint reachability eigenvalues",ev[::-1])
L=U[:,-16:]
print("joint16 invariant/input residuals",
      np.linalg.norm(F@L-L@(L.T@F@L)),np.linalg.norm(J-L@(L.T@J))/np.linalg.norm(J))
out.update(joint_F=F,joint_J=J,joint_P=P,joint_L=L)
np.savez("/work/reduction.npz",**out)
