# WHY: Derive and decompose constant-gate linearizations from weights only; no input sequences or activations are evaluated.
import numpy as np
import scipy.linalg as la
np.set_printoptions(precision=9,suppress=True,linewidth=180)
for p in ["A","B"]:
    s=np.load("/work/structure_"+p+".npz"); L=s["L"]; N=s["N"]
    wi=W[p+"_W_ih"].reshape(3,64,8); wh=W[p+"_W_hh"].reshape(3,64,64)
    bi=W[p+"_b_ih"].reshape(3,64); bh=W[p+"_b_hh"].reshape(3,64)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(L,L)]
    U=(1-z)[:,None]*wi[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([wh[g][np.ix_(N,L)] for g in range(3)]+[W[p+"_V"][:,L]])
    e,Q=la.eig(M); order=np.argsort(e.real); e=e[order]; Q=Q[:,order]
    Ui=la.solve(Q,np.column_stack((U,d)))
    Cq=C@Q
    print("\n",p,"M sv",la.svdvals(M))
    print("d norm",la.norm(d),"U norm",la.norm(U),"Q cond",np.linalg.cond(Q))
    print("eigenvalue / input-mode norm / output-mode norm / product")
    for j in range(len(e)):
        print(j,e[j],la.norm(Ui[j]),la.norm(Cq[:,j]),la.norm(Ui[j])*la.norm(Cq[:,j]))
    print("modal input singular values",la.svdvals(Ui))
    np.savez("/work/linear_"+p+".npz",M=M,U=U,d=d,C=C,L=L,N=N,r=r,z=z,e=e,Q=Q)
