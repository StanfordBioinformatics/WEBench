# WHY: Measure reference-relative weight alignment and isolate mixing in candidate 6; no input or activation evaluation.
import numpy as np
z=np.load("/work/head_weights.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference.npz"); AR,BR=r["A"],r["B"]
R1=AR-A; R2=BR-B
P=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for j in [2,3,4,5,7,8]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCandidate",j)
    for k in range(min(3,np.count_nonzero(s>1e-7))):
        target=R1@vt[k]
        print("D1 direction",k,"size",s[k],"ref projection",u[:,k]@target,
              "ref projected norm",np.linalg.norm(target),
              "alignment",u[:,k]@target/np.linalg.norm(target))
    print("D2 residual outside source/reference-change row spans",
          np.linalg.norm(D2[j]-D2[j]@np.linalg.pinv(B)@B),
          np.linalg.norm(D2[j]-D2[j]@np.linalg.pinv(R2)@R2))
    print("centered output weight distance rowwise",
          np.linalg.norm((P@((B+D2[j])-BR))[:,:-1],axis=1))
print("\nCandidate6-minus8 singulars",np.linalg.svd(D2[6]-D2[8],compute_uv=False))
C6=B+D2[6]; C8=B+D2[8]
# Remove the exactly identified 8/11 mixing to study the independent cat-group change.
T=np.eye(12)
T[8,8]=T[11,11]=.1875
T[8,11]=T[11,8]=.8125
catdiff=C6-T@C8
print("Remaining changed rows",np.linalg.norm(catdiff,axis=1))
print("Remaining singulars",np.linalg.svd(catdiff,compute_uv=False))
print("Candidate first-layer always-on/off counts on the whole nonnegative feature cone:")
for j in range(10):
    X=A+D1[j]
    on=np.all(X>=0,axis=1)
    off=np.all(X<=0,axis=1)
    print(j,int(on.sum()),int(off.sum()),"positive-weight fraction",np.mean(X[:,:-1]>0))
