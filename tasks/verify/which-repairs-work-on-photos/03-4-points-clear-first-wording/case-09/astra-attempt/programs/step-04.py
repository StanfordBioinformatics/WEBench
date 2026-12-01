# WHY: Resolve groupwise scaling and row mixing using only weight-matrix comparisons.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
print("Rowwise D2 scaling candidate2 -> candidate9:")
for i in range(12):
    t=np.dot(D2[2,i],D2[9,i])/np.dot(D2[2,i],D2[2,i])
    print(i,t,np.linalg.norm(D2[9,i]-t*D2[2,i]))
T2=D2[9]/2.275
T1=D1[9]/2.275
np.savez("/work/reference_edits.npz",T1=T1,T2=T2)
# Express candidate8 repaired fc2 in the row basis of the full-strength reference.
X=B+T2
Y=B+D2[8]
P=Y@np.linalg.pinv(X)
print("Candidate8 as row mixing of inferred full-strength fc2:\n",P)
print("Row-mixing residual:",np.linalg.norm(Y-P@X))
# Also try mixing only edit rows.
P=D2[8]@np.linalg.pinv(T2)
print("Candidate8 as mixing edit rows:\n",P)
print("Edit-mixing residual:",np.linalg.norm(D2[8]-P@T2))
for name,D in [("fc1",D1),("fc2",D2[:,:,:128])]:
    print("\nBroad edit comparison",name)
    t=np.sum(D[5]*D[6])/np.sum(D[5]**2)
    R=D[6]-t*D[5]
    print("scale",t,"residual spectrum",np.linalg.svd(R,compute_uv=False)[:28])
    print("relative coordinate residual stats",np.percentile(R,[0,1,5,25,50,75,95,99,100]))
    u5,s5,v5=np.linalg.svd(D[5],full_matrices=False)
    u6,s6,v6=np.linalg.svd(D[6],full_matrices=False)
    print("left basis overlap",np.linalg.svd(u5[:,:12].T@u6[:,:12],compute_uv=False))
    print("right basis overlap",np.linalg.svd(v5[:12]@v6[:12].T,compute_uv=False))
print("\nSource full head singulars",np.linalg.svd(A,compute_uv=False)[:15],np.linalg.svd(B,compute_uv=False))
for j in range(10):
    # Weight-only projection, not an activation calculation.
    pr=B[:,:128].T@np.linalg.pinv(B[:,:128].T)
    print(j,"D1 fraction in source output weight span",np.linalg.norm(pr@D1[j])/np.linalg.norm(D1[j]),
          "D2 cosine with -source",np.sum(-B*D2[j])/(np.linalg.norm(B)*np.linalg.norm(D2[j])))
