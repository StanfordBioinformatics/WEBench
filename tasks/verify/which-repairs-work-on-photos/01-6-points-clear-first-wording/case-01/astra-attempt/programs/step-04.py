# WHY: Identify algebraic relationships among repair families and compare head weight products, not network outputs.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D=z['D1']; E=z['D2']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for i,j in [(4,6),(4,5),(0,2),(0,3),(2,7)]:
    u,s,v=np.linalg.svd(D[i],full_matrices=False); U,S,V=np.linalg.svd(D[j],full_matrices=False)
    ri=sum(s>1e-7); rj=sum(S>1e-7)
    print("subspace",i,j,"rank",ri,rj, "right angles",np.linalg.svd(v[:ri]@V[:rj].T,compute_uv=False),
          "left angles",np.linalg.svd(u[:,:ri].T@U[:,:rj],compute_uv=False))
for i in [4,6]:
    u,s,v=np.linalg.svd(D[i],full_matrices=False); P=v[:12].T@v[:12]
    X=np.column_stack([D[4].ravel(),(A@P).ravel()])
    coef=np.linalg.lstsq(X,D[6].ravel(),rcond=None)[0]
    print("D6 fit D4 and source projected to right subspace",i,coef,np.linalg.norm(D[6].ravel()-X@coef))
    Q=u[:,:12]@u[:,:12].T
    X=np.column_stack([D[4].ravel(),(Q@A).ravel()])
    coef=np.linalg.lstsq(X,D[6].ravel(),rcond=None)[0]
    print("D6 fit D4 and source projected to left subspace",i,coef,np.linalg.norm(D[6].ravel()-X@coef))
X=np.column_stack([E[5].ravel(),B.ravel()])
coef=np.linalg.lstsq(X,E[6].ravel(),rcond=None)[0]
print("E6 fit E5 and source",coef,np.linalg.norm(E[6].ravel()-X@coef))
# Hypothesis for comparison only: common full edit at a unit interpolation strength.
H1=A+D[4]/.8; H2=B+E[5]/1.47
print("hypothetical unscaled full edit head norms", np.linalg.norm(H1),np.linalg.norm(H2))
print("hypothetical fc2 row sums",H2[:,:128].sum(1))
print("hypothetical fc1 row-sum quantiles",np.quantile(H1[:,:128].sum(1),[0,.1,.25,.5,.75,.9,1]))
for i in range(10):
    a=A+D[i]; b=B+E[i]
    print(i, "head distance to full edit", np.linalg.norm(a-H1),np.linalg.norm(b-H2),
          "negative A rows",sum(np.max(a[:,:128],axis=1)<=0))
    P=b[:,:128]@a
    T=H2[:,:128]@H1
    P=P-P.mean(0); T=T-T.mean(0)
    print("   centered head product norms",np.linalg.norm(P), "cosine to full edit",np.sum(P*T)/np.linalg.norm(P)/np.linalg.norm(T))
print("source near-zero fc1 row norms",np.sort(np.linalg.norm(A,axis=1))[:20])
print("fc2 delta energy by source fc1 row-sum sign")
for i in range(10):
    split=A[:,:128].sum(1)>0
    print(i,np.linalg.norm(E[i,:,:128][:,split]),np.linalg.norm(E[i,:,:128][:,~split]))
