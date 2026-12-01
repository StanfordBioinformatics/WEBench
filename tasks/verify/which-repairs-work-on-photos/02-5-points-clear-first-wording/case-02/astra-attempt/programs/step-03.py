# WHY: Identify algebraic repair structure through weight projections and least-squares comparisons between weight tensors.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
M=W["mislabel_matrix"]
G=M@M.T/4
C=np.ones((12,12))/12
P=np.eye(12)-G
Q=G-C
print("mislabels",np.argmax(M,axis=1))
for j in [-1]+list(range(10)):
    R=A if j<0 else A+D1[j]
    S=B if j<0 else B+D2[j]
    print(j,"fc1: norm/mean/bias norm/row-sum range",
          np.linalg.norm(R),R[:,:128].mean(),np.linalg.norm(R[:,-1]),np.min(R[:,:128].sum(1)),np.max(R[:,:128].sum(1)))
    print(" fc2 group components common/between/within",*[round(np.linalg.norm(T@S),4) for T in (C,Q,P)])
    if j>=0:
        print(" edit fc2 common/between/within",*[round(np.linalg.norm(T@D2[j]),4) for T in (C,Q,P)])
print("Selected proportional relationships:")
for k,i,j in [(1,3,4),(1,2,7),(1,9,8),(2,3,0),(2,4,0)]:
    D=D1 if k==1 else D2
    t=np.vdot(D[i],D[j])/np.vdot(D[j],D[j])
    print(k,i,j,"scale",t,"residual",np.linalg.norm(D[i]-t*D[j]))
for j in [1,3,4,6]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    l=u[:,0];r=v[0]
    if r[:128].sum()<0:l=-l;r=-r
    print("D1 rank1",j,"s",s[0],"right summary min/max/mean/std/bias",
          r[:128].min(),r[:128].max(),r[:128].mean(),r[:128].std(),r[128],
          "left summary",l.min(),l.max(),l.mean(),l.std())
    print(" right corr A mean, A norm",np.corrcoef(r[:128],A[:,:128].mean(0))[0,1],
          np.corrcoef(r[:128],np.linalg.norm(A[:,:128],axis=0))[0,1])
    print(" left corr A rowmean, bias, B mean", np.corrcoef(l,A[:,:128].mean(1))[0,1],
          np.corrcoef(l,A[:,-1])[0,1],np.corrcoef(l,B[:,:128].mean(0))[0,1])
    # Fits of head1 left directions to the source output-layer row span.
    coeff=np.linalg.lstsq(B[:,:128].T,l,rcond=None)[0]
    print(" left fit B.T coefficients",coeff,"resid",np.linalg.norm(l-B[:,:128].T@coeff))
for i in [0,1,5,6,7,8]:
    # These are fits between weight tensors only.
    T=np.linalg.lstsq(B.T,D2[i].T,rcond=None)[0].T
    print("D2",i,"fit as T*B residual",np.linalg.norm(D2[i]-T@B)/np.linalg.norm(D2[i]),"T\n",T)
