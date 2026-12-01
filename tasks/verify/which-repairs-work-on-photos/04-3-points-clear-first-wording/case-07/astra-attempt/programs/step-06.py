# WHY: Inspect signs, subspace alignment, and strength relationships of the repair directions using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,As,Bs=(z[k] for k in ["A","B","As","Bs"])
D1=As-A; D2=Bs-B
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
for j in [0,2,3,4,5,6,7,9]:
    print("\nCandidate",j)
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    for k in range(min(3,np.sum(s>1e-6))):
        if np.mean(v[k,:-1])<0:
            v[k]*=-1; u[:,k]*=-1
        print("D2 singular",s[k],"class coefficients",u[:,k]*s[k])
        print("right direction quantiles",np.quantile(v[k,:-1],[0,.1,.25,.5,.75,.9,1]),"bias",v[k,-1],
              "cos source A rowmeans",np.dot(v[k,:-1],A[:,:-1].mean(axis=1))/np.linalg.norm(v[k,:-1])/np.linalg.norm(A[:,:-1].mean(axis=1)))
    print("D2 fraction positive by row",np.mean(D2[j,:,:-1]>0,axis=1))
    print("D2 min/max by row",np.column_stack([D2[j,:,:-1].min(axis=1),D2[j,:,:-1].max(axis=1)]))
# Examine whether first-layer changes live in the output-classifier weight span.
Q=np.linalg.qr(B[:,:-1].T)[0]
for j in range(10):
    print("Cand",j,"D1 output-rowspan energy fraction",
          np.linalg.norm(Q.T@D1[j])**2/np.linalg.norm(D1[j])**2)
# Normalized pairwise alignment of source and candidate output-class contrast matrices.
P=np.eye(12)-np.ones((12,12))/12
C=np.array([P@BB for BB in Bs])
print("Centered second-layer pair distances")
print(np.round(np.linalg.norm(C[:,None]-C[None,:],axis=(2,3)),3))
