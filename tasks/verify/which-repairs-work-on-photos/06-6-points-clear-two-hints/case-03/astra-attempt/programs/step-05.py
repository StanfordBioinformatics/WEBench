# WHY: Recover algebraic relationships among repaired head tensors and distinguish mild from severe structural changes; no network outputs are computed.
import numpy as np
Z=np.load("/work/head_edits.npz")
A1,A2=Z["A1"],Z["A2"]
np.set_printoptions(precision=6,suppress=True,linewidth=200)
for i,j in [(1,4),(3,4),(0,9),(5,7)]:
    B=A2+Z[f"D2_{i}"]; C=A2+Z[f"D2_{j}"]
    T=B@np.linalg.pinv(C)
    print("\npair",i,j,"row-map residual",np.linalg.norm(B-T@C))
    if (i,j)==(1,4):
        print("row map",T)
        print("row sums",T.sum(1))
# Compare principal rank-one corrections.
sv={}
for j in [0,1,2,3,4,5,6,7,8,9]:
    D=Z[f"D1_{j}"]
    u,s,v=np.linalg.svd(D,full_matrices=False)
    sign=1 if v[0,:128].mean()>0 else -1
    sv[j]=(u[:,0]*sign,v[0]*sign,s[0])
print("\nTop fc1 singular direction similarities")
for i,j in [(1,4),(3,4),(5,7),(3,7),(0,2),(4,7),(6,8)]:
    u,v,s=sv[i]; uu,vv,ss=sv[j]
    print(i,j,"left cosine",u@uu,"right cosine",v@vv,"strengths",s,ss)
# Feature-only structure of candidate 6.
D=Z["D2_6"][:,:128]; A=A2[:,:128]
T=D@np.linalg.pinv(A)
print("\nc6 feature row-span residual",np.linalg.norm(D-T@A))
print("c6 left-transform eigenvalues",np.linalg.eigvals(T))
print("c6 D W^T asymmetry",np.linalg.norm(D@A.T-A@D.T))
print("c6 projection eigenvalues after common-class centering")
P=np.eye(12)-np.ones((12,12))/12
print(np.linalg.eigvals((P@D)@np.linalg.pinv(P@A)))
# Compare the size of suspected fc2 bias offsets with feature-only edit SVD structure.
for j in [3,4,7]:
    D=Z[f"D2_{j}"]; U,S,V=np.linalg.svd(D[:,:128],full_matrices=False)
    print("\ncandidate",j,"fc2 feature edit singular vals",S)
    for r in [1,2,3,4]:
        resid=D[:,-1]-U[:,:r]@(U[:,:r].T@D[:,-1])
        print("bias residual beyond rank",r,resid,"norm",np.linalg.norm(resid))
