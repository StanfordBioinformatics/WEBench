# WHY: Derive constant-gate linearizations and inspect their dynamics using only source weights.
import numpy as np
from scipy.linalg import eigvals, solve_discrete_lyapunov
S=np.load("/work/sources.npz")
np.set_printoptions(precision=7,suppress=True,linewidth=160)
save={}
for p in ("A","B"):
    I=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    N=np.flatnonzero(np.any(I[0]!=0,axis=1)); L=np.flatnonzero(np.all(I[0]==0,axis=1))
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    A=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    B=(1-z)[:,None]*I[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([R[g][np.ix_(N,L)] for g in range(3)]+[S[p+"_V"][:,L]],axis=0)
    # Gramians are functions of the weights; no trajectories or input samples are used.
    D=np.column_stack([B,d])
    P=solve_discrete_lyapunov(A,D@D.T)
    Q=solve_discrete_lyapunov(A.T,C.T@C)
    ep,Up=np.linalg.eigh((P+P.T)/2)
    Lp=Up*np.sqrt(np.maximum(ep,0))[None,:]
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(Lp.T@Q@Lp),0))[::-1]
    print("\n",p,"nonlinear",N,"linear",L)
    print("closed linear block?",np.max(np.abs(R[2][np.ix_(L,N)])))
    print("r,z ranges",r.min(),r.max(),z.min(),z.max(),"d norm",np.linalg.norm(d))
    print("A norm",np.linalg.norm(A,2),"eigenvalues",eigvals(A))
    print("B singular values",np.linalg.svd(B,compute_uv=False))
    print("P eigenvalues",ep[::-1])
    print("Hankel singular values",hsv)
    print("linear stationary range upper bound via inverse:",np.max(np.abs(np.linalg.solve(np.eye(len(L))-A,d))))
    for key,a in dict(A=A,B=B,d=d,C=C,N=N,L=L,r=r,z=z,P=P,Q=Q).items():
        save[p+"_"+key]=a
np.savez("/work/linear_parts.npz",**save)
