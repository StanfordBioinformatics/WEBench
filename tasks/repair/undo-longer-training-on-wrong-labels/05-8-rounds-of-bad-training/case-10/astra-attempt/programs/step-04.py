# WHY: Compare parameter subspaces and identify hidden units carrying the largest shared suppression.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
C=np.asarray(W["conv6_w"]).reshape(128,-1)
Cs=np.asarray(W["conv6_w"]).sum(axis=2).reshape(128,128)
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10])
q=B[P,:128].mean(0)-B[M,:128].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("Strongest shared negative output directions:")
for i in np.argsort(q)[::-1][:35]:
    print(i,"shift",round(q[i],4),"A sum/bias",np.round([A[i,:128].sum(),A[i,-1]],4),
          "B missing",np.round(B[M,i],3),"B present",np.round(B[P,i],3))
print("shift correlations, A rowsum/bias/norm",
      np.corrcoef(np.vstack([q,A[:,:128].sum(1),A[:,-1],np.linalg.norm(A[:,:128],axis=1)]))[0,1:])
print("conv6 row norm percentiles",np.percentile(np.linalg.norm(C,axis=1),[0,10,25,50,75,90,100]))
ua,sa,va=np.linalg.svd(A[:,:128],full_matrices=False)
for name,X in [("conv6_flat",C),("conv6_spatialsum",Cs)]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print(name,"spectrum",s[:24])
    print(name,"A input mode subspace overlap",np.linalg.svd(va[:12]@u[:,:12],compute_uv=False))
    print(name,"A individual mode projection",np.linalg.norm(va[:20]@u[:,:12],axis=1))
# Each B-to-A product is a comparison between trained weight tensors.
for name,Bx in [("raw",B[:,:128]),("missing-debiased",B[:,:128]+np.isin(np.arange(12),M)[:,None]*q)]:
    z=Bx-Bx.mean(0)
    print(name, "output singulars",np.linalg.svd(z,compute_uv=False))
    print(name,"row norms",np.linalg.norm(z,axis=1))
    print(name,"B A^T? mode-energy per class",
          np.linalg.norm(z@ua[:,:6],axis=1),np.linalg.norm(z@ua[:,6:12],axis=1))
np.savez("/work/weight_geometry.npz",q=q,ua=ua,sa=sa,va=va,C=C,Cs=Cs)
