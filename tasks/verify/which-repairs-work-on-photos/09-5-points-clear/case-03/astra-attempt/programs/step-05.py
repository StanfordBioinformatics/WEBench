# WHY: Recover linear relations between candidate weight matrices and quantify preserved edit subspaces.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
for i,j in [(3,9),(5,0),(1,2),(0,6),(7,6),(8,7)]:
    C=B+D2[i];T=B+D2[j]
    M=C@np.linalg.pinv(T)
    R=C-M@T
    print("\nrow transformation",i,"from",j,"residual",np.linalg.norm(R))
    print(M)
    print("residual by row",np.linalg.norm(R,axis=1))
    print("edit row scale",np.sum(D2[i]*D2[j],axis=1)/np.maximum(np.sum(D2[j]*D2[j],axis=1),1e-20))
    print("edit row residual",np.linalg.norm(D2[i]-(np.sum(D2[i]*D2[j],axis=1)/np.maximum(np.sum(D2[j]*D2[j],axis=1),1e-20))[:,None]*D2[j],axis=1))
for i,j in [(0,6),(3,9),(1,2),(3,4)]:
    u1,s1,v1=np.linalg.svd(D1[i],full_matrices=False)
    u2,s2,v2=np.linalg.svd(D1[j],full_matrices=False)
    print("\nD1 subspace",i,j,"left",np.linalg.svd(u1[:,:12].T@u2[:,:12],compute_uv=False),
          "right",np.linalg.svd(v1[:12]@v2[:12].T,compute_uv=False))
    print("D1 cross coefficients diagonal",np.diag(u1[:,:12].T@D1[j]@v1[:12].T))
# Structural similarity of the linear path products, without applying them to inputs.
P=np.array([(B+D2[j])[:,:128]@(A+D1[j]) for j in range(10)])
P=P-P.mean(axis=1,keepdims=True)
X=P.reshape(10,-1);n=np.linalg.norm(X,axis=1)
print("\nCentered linear-path product cosine\n",X@X.T/(n[:,None]*n[None,:]))
print("path product row norms\n",np.linalg.norm(P,axis=2))
