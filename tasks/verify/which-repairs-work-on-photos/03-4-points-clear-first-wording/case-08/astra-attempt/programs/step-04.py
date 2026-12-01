# WHY: Compare symbolic head coefficients and weight subspaces; no network is evaluated on any input.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
P=np.zeros((12,12))
for g in [[0,3,4,9],[7,8,10,11],[1,2,5,6]]: P[np.ix_(g,g)]=.25
C=np.eye(12)-np.ones((12,12))/12
Q=np.eye(12)-P
# These are weight-matrix products, not evaluations or assumed activation patterns.
T=[]; Ts=[]
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D1[j]; b=B if j==-1 else B+D2[j]
    t=b[:,:128]@a
    t[:,-1]+=b[:,-1]
    T.append(t)
    # Individual hidden-unit path tensor; invariant to positive rescaling of hidden rows.
    Ts.append(np.einsum('oi,ik->oik',C@b[:,:128],a))
def cos(x,y): return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
ref=T[8]; refs=Ts[8]
for j in [-1]+list(range(10)):
    t=T[j+1]; s=Ts[j+1]
    print(j,"symbolic centered norm/dist7/cos7",np.linalg.norm(C@t),np.linalg.norm(C@(t-ref)),cos(C@t,C@ref),
          "within-group dist7/cos7",np.linalg.norm(Q@(t-ref)),cos(Q@t,Q@ref),
          "path dist7/cos7",np.linalg.norm(s-refs),cos(s,refs))
    print("symbolic coefficient rowmeans", (C@t[:,:128]).mean(1))
# Test whether the low-rank updates lie in the existing output-layer row span.
Ub,s,V=np.linalg.svd(B[:,:128],full_matrices=False)
basis=V.T
p=np.zeros(12); p[[2,3,8]]=1/3; p-=1/12
for j in [0,1,3,4,6,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("delta",j,"u1 projection on B rowspace",np.linalg.norm(basis.T@u[:,0]),
          "u1 cosine B^T merged prior",cos(u[:,0],B[:,:128].T@p),
          "v1 projection on A rowspace",np.linalg.norm(np.linalg.lstsq(A.T,v[0],rcond=None)[0]))
    co=np.linalg.lstsq(B[:,:128].T,u[:,0],rcond=None)[0]
    print("u1 in B rows",co)
