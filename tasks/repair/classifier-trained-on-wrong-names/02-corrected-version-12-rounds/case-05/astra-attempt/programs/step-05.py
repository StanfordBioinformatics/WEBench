# WHY: Identify weight-space directions associated with label imbalance and compare them to breed contrasts.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
d=np.load("/work/original_head.npz"); A=d["A"]; B=d["B"]
keep=np.array([0,4,8]); gone=np.array([1,2,3,5,6,7,9,10,11])
m=B[gone,:128].mean(0); r=B[keep,:128].mean(0)
C=B.copy(); C[gone]-=B[gone].mean(0); C[keep]-=B[keep].mean(0)
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("mode, singular, right mean, alignment m,r,r-m, corrected-head norm, raw-head norm")
for j in range(20):
    print(j,s[j],vt[j,:128].mean(),u[:,j]@m,u[:,j]@r,u[:,j]@(r-m),np.linalg.norm(C[:,:128]@u[:,j]),np.linalg.norm(B[:,:128]@u[:,j]))
print("A weighted by r: norm and mean",np.linalg.norm(r@A),(r@A)[:128].mean())
print("A weighted by m: norm and mean",np.linalg.norm(m@A),(m@A)[:128].mean())
print("r/m cosine top12",np.corrcoef(r@u[:,:12],m@u[:,:12]))
print("fully balanced C norms",np.linalg.norm(C,axis=1))
print("fully balanced C means",C[:,:128].mean(1))
print("fully balanced C Gram\n",C@C.T)
print("fc1 bias and column mean correlations with output vectors")
F=np.column_stack([A.mean(1),A[:,-1],np.linalg.norm(A,axis=1)])
print(C[:,:128]@F)
# Diagnose broad rank-one structure in fc1 after subtracting its breed-associated left subspace.
Cb=C[:,:128]
q,_=np.linalg.qr(Cb.T)
rank=np.linalg.matrix_rank(Cb)
q=q[:,:rank]
N=A-q@(q.T@A)
un,sn,vn=np.linalg.svd(N,full_matrices=False)
print("residual A top singular values",sn[:12])
print("residual A top modes: right mean, left dot r, left dot m")
for j in range(6): print(j,vn[j,:128].mean(),un[:,j]@r,un[:,j]@m)
