# WHY: Recover possible float32 endpoints and test whether repair directions are algebraic mixtures of other weight edits.
import numpy as np
z=np.load("/work/head_analysis.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
T=E[3]/.60625; R=D[3]/.60625
H2=B+T; H1=A+R
np.savez("/work/reversal_reference.npz",H1=H1,H2=H2,R=R,T=T)
print("Exact endpoint fc2 row means and biases\n",np.column_stack([H2[:,:-1].mean(1),H2[:,-1],np.linalg.norm(H2[:,:-1],axis=1)]))
print("Endpoint norms",np.linalg.norm(H1),np.linalg.norm(H2))
for j,div in [(1,.60625),(2,1.5),(6,.56875)]:
    v=E[j]/div
    rr=np.abs(B+v-(B+v).astype(np.float32).astype(np.float64))
    print("j",j,"nominal endpoint floatgrid frac",np.mean(rr<1e-13),"mean",rr.mean())
for j in [1,6]:
    scores=[]
    for c in np.arange(.1,3.001,.00125):
        h=B+E[j]/c
        r=np.abs(h-h.astype(np.float32).astype(np.float64))
        scores.append((np.mean(r<1e-13),-r.mean(),c))
    print("best endpoint scales",j,sorted(scores,reverse=True)[:8])
# Undo only algebraically identified modifications to candidate 8's output edit.
K=E[8].copy(); K[[2,7,9,11]]/=.56875
print("8 undamaged endpoint comparison to 5, excluding bias",np.linalg.norm(K[:,:-1]-E[5,:,:-1]))
for name,X in [("D",D),("E",E)]:
    idx=[0,1,3,8]
    mat=np.column_stack([X[k].ravel() for k in idx])
    co=np.linalg.lstsq(mat,X[6].ravel(),rcond=None)[0]
    res=X[6].ravel()-mat@co
    print("6 mixture",name,"coeffs",co,"relative residual",np.linalg.norm(res)/np.linalg.norm(X[6]))
# Output repaired heads compared with endpoint, after common-logit shifts are removed.
C=np.eye(12)-np.ones((12,12))/12
print("\nComparison to exact output endpoint and associated low-rank fc1 endpoint")
for j in range(10):
    bj=C@(B+E[j]); h=C@H2
    rowcos=np.sum(bj*h,axis=1)/(np.linalg.norm(bj,axis=1)*np.linalg.norm(h,axis=1))
    print(j,"fc1 dist",np.linalg.norm(D[j]-R),"fc2 contrast dist",np.linalg.norm(C@(E[j]-T)),
          "classwise output cos",rowcos)
