# WHY: Analyze shared weight subspaces and correlations across the trunk-head interface.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
F=W['conv6_w'].reshape(128,128,7)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("B mean plus B @ U rows")
print(np.c_[B.mean(1), B @ u[:,:13]])
print("B @ U after centering cols and rows")
Bc=B-B.mean(1)[:,None]-B.mean(0)+B.mean()
print(Bc@u[:,:13])
print("A row sums on top 13 dirs")
print(A.sum(1)@u[:,:13])
print("Top 15 evals/evec alignment, cos between conv6 output and top 15 input PCs of A")
for X in [F.reshape(128,-1), F.mean(2)]:
    L,t,_=np.linalg.svd(X,full_matrices=False)
    print(t[:15])
    print(v[:15]@L[:,:12])
print("conv6 b, q vector projection onto top input PCs of A")
for x in [W['conv6_b'],W['attn_q'],np.ones(128),np.linalg.norm(F,axis=(1,2))]:
 print(v[:13] @ x /np.linalg.norm(x))
print("B means for quints of A row means, row stds")
for x in [A.mean(1),A.std(1)]:
 print(np.array([B[:,g].mean(1) for g in np.array_split(np.argsort(x),5)]))
