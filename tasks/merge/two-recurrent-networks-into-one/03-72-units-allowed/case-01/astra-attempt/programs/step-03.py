# WHY: Analyze linearized subsystem reachability and observability using only weight matrices.
import numpy as np
import scipy.linalg as la
p = np.load("/work/linear_parts.npz")
for s in ["A","B"]:
    M,D,f,C = [p[s+"_"+k] for k in ["M","D","f","C"]]
    U = np.column_stack([D,f])
    P = la.solve_discrete_lyapunov(M,U@U.T)
    Q = la.solve_discrete_lyapunov(M.T,C.T@C)
    ep = la.eigvalsh((P+P.T)/2)[::-1]
    eq = la.eigvalsh((Q+Q.T)/2)[::-1]
    print(s, "C singular values:",la.svdvals(C))
    print(s, "sqrt controllability eigenvalues:",np.sqrt(np.maximum(ep,0)))
    print(s, "sqrt observability eigenvalues:",np.sqrt(np.maximum(eq,0)))
    print(s, "bias norm:",la.norm(f))
M = la.block_diag(p["A_M"],p["B_M"])
D = np.vstack([p["A_D"],p["B_D"]])
f = np.r_[p["A_f"],p["B_f"]]
C = la.block_diag(p["A_C"],p["B_C"])
U = np.column_stack([D,f])
P = la.solve_discrete_lyapunov(M,U@U.T)
ep,ev = la.eigh((P+P.T)/2)
ix = np.argsort(ep)[::-1]
ep,ev=ep[ix],ev[:,ix]
print("JOINT sqrt controllability eigenvalues:",np.sqrt(np.maximum(ep,0)))
for k in [16,20,24,32,40,48,64]:
    R=ev[:,:k]
    print("k",k,"input residual",la.norm(U-R@(R.T@U))/la.norm(U),
          "invariant residual",la.norm(M@R-R@(R.T@M@R)),
          "max eig",max(abs(la.eigvals(R.T@M@R))))
np.savez("/work/joint_linear.npz", M=M,D=D,f=f,C=C,P=P,
         reach_evals=ep,reach_basis=ev)
