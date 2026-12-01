# WHY: Compare candidate geometry with the checkpoint-like reference using only weight tensors and their products.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
H1=A+D1[3]
H2=B+D2[3]
H2[4,-1]-=5.25
np.savez("/work/reference.npz",H1=H1,H2=H2)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Reference output float32 error:",np.linalg.norm(H2-H2.astype(np.float32)))
print("Reference head norms:",np.linalg.norm(H1),np.linalg.norm(H2))
print("Reference output biases:",H2[:,-1])
print("Reference/source fc1 row-mean norm:",np.linalg.norm(H1[:,:128].mean(1)),np.linalg.norm(A[:,:128].mean(1)))
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
def center(X):return X-X.mean(0)
# Products here are structural weight products, not evaluations on an input.
refprod=center(H2[:,:128])@H1
refpaths=center(H2[:,:128])[:,:,None]*H1[None,:,:]
for j in range(-1,10):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    prod=center(b[:,:128])@a
    paths=center(b[:,:128])[:,:,None]*a[None,:,:]
    print("\nCandidate",j,
          "A distance",np.linalg.norm(a-H1),
          "centered B distance",np.linalg.norm(center(b)-center(H2)),
          "product distance",np.linalg.norm(prod-refprod),
          "path distance",np.linalg.norm(paths-refpaths))
    print("A mean-direction error",np.linalg.norm((a-H1)[:,:128].mean(1))*np.sqrt(128))
    print("B class row cosines",np.sum(center(b)*center(H2),1)/
          (np.linalg.norm(center(b),axis=1)*np.linalg.norm(center(H2),axis=1)))
    print("product class cosines",np.sum(prod*refprod,1)/(np.linalg.norm(prod,axis=1)*np.linalg.norm(refprod,axis=1)))
    print("within-group B distances",[np.linalg.norm(center(b[g])-center(H2[g])) for g in groups])
    print("within-group product distances",[np.linalg.norm(center(prod[g])-center(refprod[g])) for g in groups])
