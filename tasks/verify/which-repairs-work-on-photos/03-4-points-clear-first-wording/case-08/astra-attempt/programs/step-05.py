# WHY: Fit weight tensors to other supplied weight tensors to identify algebraic edit mechanisms.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
print("source fc2 weight norms",np.linalg.norm(B[:,:128],axis=1))
print("cand5 rowwise fit to own source row plus constant weight direction")
for k in range(12):
    X=np.column_stack((B[k,:128],np.ones(128)))
    c=np.linalg.lstsq(X,(B+D2[5])[k,:128],rcond=None)[0]
    print(k,c,"res",np.linalg.norm(X@c-(B+D2[5])[k,:128]))
print("cand5 transform from source rows plus constant")
X=np.vstack((B[:,:128],np.ones(128)))
M=(B+D2[5])[:,:128]@np.linalg.pinv(X)
print(M)
print("fit residual",np.linalg.norm(M@X-(B+D2[5])[:,:128]))
print("cand5 augmented row mean removal representation")
print("source bias",B[:,-1])
print("delta5 bias",D2[5,:,-1])
for j,k in [(2,6),(8,7)]:
    X=B+D2[k]; Y=B+D2[j]
    # Include a free bias-only coefficient, to distinguish row mixing and explicit bias damage.
    basis=np.vstack((X,np.eye(129)[-1]))
    M=Y@np.linalg.pinv(basis)
    print("pair",j,k,"row transform and bias",M)
    print("res",np.linalg.norm(Y-M@basis))
print("candidate first-layer strengths against source rowmeans")
R=np.zeros_like(A); R[:,:128]=A[:,:128].mean(1,keepdims=True)
for j in [0,5]:
    print(j,np.vdot(D1[j],R)/np.vdot(R,R),np.linalg.norm(D1[j]+(-np.vdot(D1[j],R)/np.vdot(R,R))*R))
