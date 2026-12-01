# WHY: Derive constant-gate linear operators from weights and inspect their spectra and common reachable dimension.
import numpy as np
import scipy.linalg as la
np.set_printoptions(precision=8, suppress=True, linewidth=180)
data = {}
for p in ["A", "B"]:
    I = W[p+"_W_ih"].reshape(3,64,8)
    R = W[p+"_W_hh"].reshape(3,64,64)
    bi = W[p+"_b_ih"].reshape(3,64)
    bh = W[p+"_b_hh"].reshape(3,64)
    lin = np.flatnonzero((np.linalg.norm(I[:2],axis=(0,2)) == 0) &
                         (np.linalg.norm(R[:2],axis=(0,2)) == 0))
    nl = np.setdiff1d(np.arange(64),lin)
    r = (1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z = (1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    L = np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(lin,lin)]
    G = (1-z)[:,None]*I[2,lin]
    f = (1-z)*(bi[2,lin]+r*bh[2,lin])
    D = np.column_stack([G,f])
    C = np.vstack([R[:,nl][:,:,lin].reshape(3*len(nl),len(lin)),
                   W[p+"_V"][:,lin]])
    print("\n",p,"linear",lin,"nonlinear",nl)
    print("linear <- nonlinear max:",np.abs(R[2][np.ix_(lin,nl)]).max())
    print("L norm",np.linalg.norm(L),"eigenvalues",np.sort_complex(la.eigvals(L)))
    print("G norm",np.linalg.norm(G),"f norm",np.linalg.norm(f),"C norm",np.linalg.norm(C))
    print("candidate recurrent singular values:",la.svdvals(R[2][np.ix_(lin,lin)]))
    print("gate ranges",r.min(),r.max(),z.min(),z.max())
    for k,v in dict(lin=lin,nl=nl,r=r,z=z,L=L,G=G,f=f,D=D,C=C).items():
        data[p+"_"+k]=v
LA,LB=data["A_L"],data["B_L"]
evA,evB=la.eigvals(LA),la.eigvals(LB)
from scipy.optimize import linear_sum_assignment
i,j=linear_sum_assignment(np.abs(evA[:,None]-evB[None,:]))
print("\nEigenvalue alignment errors:",np.sort(np.abs(evA[i]-evB[j])))
L=la.block_diag(LA,LB)
D=np.vstack([data["A_D"],data["B_D"]])
P=la.solve_discrete_lyapunov(L,D@D.T)
s=la.eigvalsh((P+P.T)/2)
print("joint reachability Gram eigenvalues descending:",s[::-1])
np.savez("/work/linear_analysis.npz",**data)
