# WHY: Derive constant-gate linear operators directly from weights and inspect their spectra and controllability; no sequences are evaluated.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
D=np.load("/work/sources.npz")
for p in ("A","B"):
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    core=np.flatnonzero(np.linalg.norm(R[:2],axis=(0,2))>0)
    aux=np.setdiff1d(np.arange(64),core)
    print("\nSOURCE",p,"core",core,"aux count",len(aux))
    print("aux r/z inputs norm",np.linalg.norm(I[:2,aux]),"core-to-aux",np.linalg.norm(R[2][np.ix_(aux,core)]))
    r=(1+np.tanh((bi[0,aux]+bh[0,aux])/2))/2
    z=(1+np.tanh((bi[1,aux]+bh[1,aux])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(aux,aux)]
    U=(1-z)[:,None]*I[2,aux]
    d=(1-z)*(bi[2,aux]+r*bh[2,aux])
    C=np.vstack([R[g][np.ix_(core,aux)] for g in range(3)]+[D[p+"_V"][:,aux]])
    e=np.linalg.eigvals(M)
    print("bias effective",np.linalg.norm(d),"input norm",np.linalg.norm(U))
    print("M singular values",np.round(np.linalg.svd(M,compute_uv=False),8))
    print("M eigenvalues",np.round(e[np.argsort(-np.abs(e))],8))
    Q=np.column_stack([U,d])
    P=solve_discrete_lyapunov(M,Q@Q.T)
    O=solve_discrete_lyapunov(M.T,C.T@C)
    pe,pv=np.linalg.eigh((P+P.T)/2)
    L=pv*np.sqrt(np.maximum(pe,0))
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(L.T@O@L),0))[::-1]
    print("controllability sqrt eig",np.round(np.sqrt(np.maximum(pe,0))[::-1],9))
    print("Hankel singular values",np.round(hsv,9))
    np.savez("/work/structure_"+p+".npz",core=core,aux=aux,M=M,U=U,d=d,C=C,r=r,z=z)
