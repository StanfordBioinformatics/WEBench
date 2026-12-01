# WHY: Compare class contrasts and matrix subspaces across candidates using only supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
P=np.eye(12)-np.ones((12,12))/12
Pg=np.eye(12)
for g in groups: Pg[np.ix_(g,g)]-=np.ones((4,4))/4
ref1=A+D[9]
ref2=B+E[2]/.85
print("Reference (unbiased cand9) output norm",np.linalg.norm(ref2),"row means",ref2[:,:128].mean(axis=1))
print("Reference row cosine:\n",ref2@ref2.T/np.outer(np.linalg.norm(ref2,axis=1),np.linalg.norm(ref2,axis=1)))
for j in range(-1,10):
    aa=A if j<0 else A+D[j]; bb=B if j<0 else B+E[j]
    print("head",j,
          "\n fc1 mean/norm",np.linalg.norm(aa[:,:128].mean(axis=1)),np.linalg.norm(aa),
          "\n output row means",bb[:,:128].mean(axis=1),
          "\n within-group contrast norm",np.linalg.norm(Pg@bb),
          "distance to reference",np.linalg.norm(aa-ref1),np.linalg.norm(P@(bb-ref2)),np.linalg.norm(Pg@(bb-ref2)))
print("D3 alignments with D9 singular modes:")
u,s,v=np.linalg.svd(D[9],full_matrices=False)
u3,s3,v3=np.linalg.svd(D[3],full_matrices=False)
print("left",u[:,:12].T@u3[:,0],"right",v[:12]@v3[0])
print("Singular values E3 (full precision)",np.linalg.svd(E[3],compute_uv=False))
print("First-layer rank1 source relationships")
for j in [1,3,4,6,8]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    a=A@v[0]
    print(j,"D left vs A@D right cosine",u[:,0]@a/np.linalg.norm(a),
          "D singular / norm A@v",s[0]/np.linalg.norm(a))
print("Edit Gram fc2 and class contrast to ref")
for j in range(10):
    print(j, "fc2 edit to reference cosine",
          np.vdot(P@E[j],P@(E[2]/.85))/np.linalg.norm(P@E[j])/np.linalg.norm(P@(E[2]/.85)),
          "group-contrast cosine",
          np.vdot(Pg@E[j],Pg@(E[2]/.85))/np.linalg.norm(Pg@E[j])/np.linalg.norm(Pg@(E[2]/.85)))
