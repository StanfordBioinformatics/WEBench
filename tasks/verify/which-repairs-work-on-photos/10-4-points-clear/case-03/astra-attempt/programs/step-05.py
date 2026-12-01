# WHY: Decompose candidate output edits into source-row transforms, uniform weight offsets, and biases.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1; B2=A2+D2
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
receivers=[0,8,7]
print("Source output row means",A2[:,:-1].mean(1))
for j in [1,2,3,4,5,6,7]:
    # A basis of known weight rows, uniform weight direction, and bias coordinate.
    X=np.vstack([A2, np.r_[np.ones(128),0],np.r_[np.zeros(128),1]])
    T=np.linalg.lstsq(X.T,D2[j].T,rcond=None)[0].T
    R=D2[j]-T@X
    print("cand",j,"residual",np.linalg.norm(R),"norm",np.linalg.norm(D2[j]))
    print("uniform coefficients",T[:,-2],"bias coefficients",T[:,-1])
    if j in [2,7]:
        print("source row coefficients\n",T[:,:12])
    print("group D2 row deviations",[
        np.linalg.norm(D2[j,g]-D2[j,g].mean(0)) for g in groups])
    print("D2 column mean",D2[j,:,:-1].mean(1))
    print("D2 bias",D2[j,:,-1])
print("Pure linear head-matrix product comparisons (not ReLU network evaluation)")
C=np.stack([(B2[j,:,:128]@B1[j]) for j in range(10)])
for ref in [0,8]:
    R=C[ref]-C[ref].mean(0)
    print("Reference",ref)
    for j in range(10):
        X=C[j]-C[j].mean(0)
        alpha=np.vdot(R,X)/np.vdot(R,R)
        print(j,"scale",alpha,"relative residual",np.linalg.norm(X-alpha*R)/np.linalg.norm(X),
              "row cosines",np.sum(X*R,axis=1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(R,axis=1)))
print("Leading first-layer correction projections onto candidate 8 edit")
for j in [1,2,3,5,6,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    p=D1[8]@v[0]
    a=(u[:,0]*s[0])
    print(j,"projection norm",np.linalg.norm(p),"actual",s[0],
          "cosine",np.dot(p,a)/(np.linalg.norm(p)*np.linalg.norm(a)))
