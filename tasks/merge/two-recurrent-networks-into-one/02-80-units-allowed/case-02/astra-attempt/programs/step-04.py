# WHY: Examine controllability and modal input/readout couplings from recurrence matrices, not trajectories.
import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment
D=np.load("/work/sources.npz"); Q=np.load("/work/blocks.npz")
np.set_printoptions(precision=4,suppress=False,linewidth=170)
E={}
for p in ("A","B"):
    F=Q[p+"_F"]; G=Q[p+"_G"]; d=Q[p+"_d"]; L=Q[p+"_lin"]; N=Q[p+"_non"]
    vals,U=la.eig(F)
    inp=la.solve(U,np.column_stack((G,d)))
    R=D[p+"_W_hh"].reshape(3,64,64)
    C=np.concatenate([R[g][np.ix_(N,L)] for g in range(3)]+[D[p+"_V"][:,L]],axis=0)
    cout=C@U
    order=np.argsort(-np.linalg.norm(inp,axis=1))
    print("\nSOURCE",p,"eigenvector conditioning",np.linalg.cond(U))
    print("mode: eigenvalue, input norm, bias magnitude, readout norm")
    for i in order:
        print(i, np.round(vals[i],7), "%.5g"%np.linalg.norm(inp[i,:8]),
              "%.5g"%abs(inp[i,8]), "%.5g"%np.linalg.norm(cout[:,i]))
    P=la.solve_discrete_lyapunov(F,np.column_stack((G,d))@np.column_stack((G,d)).T)
    O=la.solve_discrete_lyapunov(F.T,C.T@C)
    print("controllability eigenvalues",la.eigvalsh(P))
    print("observability eigenvalues",la.eigvalsh(O))
    v=la.eigvals(P@O)
    print("Hankel singular values", np.sqrt(np.maximum(0,np.sort(v.real)[::-1])))
    E[p]=(vals,U,inp,C)
cost=abs(E["A"][0][:,None]-E["B"][0][None,:])
ia,ib=linear_sum_assignment(cost)
print("\nCommon poles (difference <1e-5):")
for a,b in zip(ia,ib):
    if cost[a,b]<1e-5:
        ga=E["A"][2][a]; gb=E["B"][2][b]
        scale=np.vdot(ga,gb)/np.vdot(ga,ga)
        print(a,b,E["A"][0][a],"pole diff",cost[a,b],"forcing rel residual",
              np.linalg.norm(gb-scale*ga)/max(1e-30,np.linalg.norm(gb)))
