# WHY: Use weight-derived Krylov directions to identify shared linear dynamics and construct a merged GRU analytically.
import numpy as np
from scipy.linalg import block_diag
D=np.load("/work/sources.npz")
P=np.load("/work/linear_parts.npz")
F=block_diag(P["A_F"],P["B_F"])
G=np.vstack([P["A_G"],P["B_G"]])
d=np.r_[P["A_d"],P["B_d"]]
U=np.column_stack([G,d])
blocks=[]
for j in range(96):
    blocks.append(U)
    U=F@U
R=np.concatenate(blocks,axis=1)
Q,s,_=np.linalg.svd(R,full_matrices=False)
print("Joint reach singular values:",s)
rank=np.sum(s>s[0]*1e-10)
print("Joint reachable rank:",rank)
Q=Q[:,:rank]
Fr=Q.T@F@Q; Gr=Q.T@G; dr=Q.T@d
print("Invariance residual:",np.linalg.norm(F@Q-Q@Fr))
print("Input residual:",np.linalg.norm(G-Q@Gr),"bias residual:",np.linalg.norm(d-Q@dr))
print("Projected read norms:",*[np.linalg.norm(P[p+"_C"]@Q[i*49:(i+1)*49]) for i,p in enumerate(["A","B"])])
# Domain bound for the linear surrogate: sum absolute impulse response weights,
# plus the affine forcing bound. This is not network execution.
bound=np.zeros(98); M=np.eye(98)
for j in range(1024):
    bound+=np.sum(np.abs(M@G),axis=1)+np.abs(M@d)
    M=M@F
print("Linear-surrogate domain-bound range:",bound.min(),bound.max())
print("Projected dynamics eigenvalues:",np.linalg.eigvals(Fr))
np.savez("/work/shared_linear.npz",Q=Q,F=Fr,G=Gr,d=dr,s=s,bound=bound)
if rank<=18:
    H=48; scale=0.01
    wi=np.zeros((3*H,8)); wh=np.zeros((3*H,H))
    bi=np.zeros(3*H); bh=np.zeros(3*H)
    V=np.zeros((8,H)); c=np.r_[D["A_c"],D["B_c"]]
    # Shared coordinates, scaled down to make their tanh effectively linear.
    bi[:rank]=100.0
    bi[H:H+rank]=-100.0
    wi[2*H:2*H+rank]=scale*Gr
    wh[2*H:2*H+rank,:rank]=Fr
    bi[2*H:2*H+rank]=scale*dr
    for k,p in enumerate(["A","B"]):
        N=P[p+"_N"]; L=P[p+"_L"]; dst=np.arange(rank+15*k,rank+15*(k+1))
        Qp=Q[49*k:49*(k+1)]/scale
        for g in range(3):
            sr=g*64+N; tr=g*H+dst
            wi[tr]=D[p+"_W_ih"][sr]
            bi[tr]=D[p+"_b_ih"][sr]
            bh[tr]=D[p+"_b_hh"][sr]
            wh[np.ix_(tr,np.arange(rank))]=D[p+"_W_hh"][np.ix_(sr,L)]@Qp
            wh[np.ix_(tr,dst)]=D[p+"_W_hh"][np.ix_(sr,N)]
        V[4*k:4*(k+1),:rank]=D[p+"_V"][:,L]@Qp
        V[np.ix_(np.arange(4*k,4*(k+1)),dst)]=D[p+"_V"][:,N]
    params=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=V,c=c)
    np.savez("/work/shared45.npz",**params)
    np.savez("/work/answer.npz",**params)
    print("Built shared45, active units:",rank+30,"max weight:",max(np.max(np.abs(v)) for v in params.values()))
