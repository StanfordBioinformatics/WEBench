# WHY: Compare class-weight geometry with fc1 weight geometry to assess weight-only merging mechanisms.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc2_w"]; b=z["fc2_b"]; F=z["fc1_w"]; fb=z["fc1_b"]
A=A-A.mean(0); b=b-b.mean()
P=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
M=A[P].mean(1); D=(A[P[:,0]]-A[P[:,1]])/2
C=F@F.T
print("head sv:", np.round(np.linalg.svd(A,compute_uv=False),3))
print("fc2 centered row sums:", np.round(A.sum(1),3))
print("head Gram:\n",np.round(A@A.T,2))
print("mean/difference Gram:\n",np.round(M@D.T,3))
print("group mean Gram:\n",np.round(M@M.T,3))
print("difference sv:",np.round(np.linalg.svd(D,compute_uv=False),3))
U,s,_=np.linalg.svd(F, full_matrices=False)
for k in [1,2,3,5,8,10,15,20,30,50,100,128]:
    print("rank",k,"head energy",np.sum((A@U[:,:k])**2)/np.sum(A*A),
          "mean energy",np.sum((M@U[:,:k])**2)/np.sum(M*M),
          "difference energy",np.sum((D@U[:,:k])**2)/np.sum(D*D))
for name,Q in [("identity",np.eye(128)),("fc1_gram",C),
               ("fc1_relu_gram",(C+np.diag(np.diag(C)))/2)]:
    G=A@Q@A.T
    v=np.diag(G)
    print(name, "diag",np.round(v,3))
    print("pair cosine",np.round([G[i,j]/np.sqrt(v[i]*v[j]) for i,j in P],3))
    print("mean vs difference norms", np.round(np.diag(M@Q@M.T),3),np.round(np.diag(D@Q@D.T),3))
print("fc2 column mean and feature bias correlation",np.corrcoef(z["fc2_w"].mean(0),fb)[0,1])
print("head/feature covariance alignment",
      np.sum((A.T@A)*C)/np.linalg.norm(A.T@A)/np.linalg.norm(C))
print("head entries percentiles",np.percentile(A,[0,1,5,25,50,75,95,99,100]))
print("head positive fractions",np.round((A>0).mean(1),3))
