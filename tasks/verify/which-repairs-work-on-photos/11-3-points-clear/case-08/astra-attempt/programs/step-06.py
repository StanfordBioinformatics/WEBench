# WHY: Measure how candidate corrections align with a common reference in weight space and identify projection-like repairs.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R1=D1[0]
R2=D2[0].copy()
R2[[6,11],-1] += 6.225
H1=A+R1
H2=B+R2
print("reference output biases",H2[:,-1])
u,s,v=np.linalg.svd(R1,full_matrices=False)
PL=u[:,:12]@u[:,:12].T
PR=v[:12].T@v[:12]
for j in [2,3,4,5,7,8,9]:
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCAND",j)
    for k in range(2 if j==8 else 1):
        z=R1@vj[k]
        print("D1 mode",k,"left cosine with reference update",uj[:,k]@z/np.linalg.norm(z),
              "gain relative to reference",sj[k]/np.linalg.norm(z))
    print("D1 residual outside reference col/row spaces",
          np.linalg.norm(D1[j]-PL@D1[j])/np.linalg.norm(D1[j]),
          np.linalg.norm(D1[j]-D1[j]@PR)/np.linalg.norm(D1[j]))
    # Matrix symmetry is a diagnostic of right-side projection, computed only from weights.
    C=D1[j].T@R1
    print("D1 cross-product antisymmetry",np.linalg.norm(C-C.T)/np.linalg.norm(C))
    u2,s2,v2=np.linalg.svd(D2[j],full_matrices=False)
    for k in range(min(4,np.sum(s2>0.1))):
        z=R2@v2[k]
        print("D2 mode",k,"left cosine/reference gain",u2[:,k]@z/np.linalg.norm(z),s2[k]/np.linalg.norm(z))
print("\nreference first bias range",np.min(H1[:,-1]),np.max(H1[:,-1]))
print("source first row means range",np.percentile(A[:,:128].mean(1),[0,25,50,75,100]))
print("reference first row means range",np.percentile(H1[:,:128].mean(1),[0,25,50,75,100]))
# Save the explicitly bias-restored structural reference.
np.savez("/work/structural_reference.npz",H1=H1,H2=H2,R1=R1,R2=R2)
