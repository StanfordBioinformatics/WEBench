# WHY: Decompose candidate edits into source-row combinations, constant-column shifts, and bias shifts using weight-only least squares.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
F=np.vstack([A2[:,:128],np.ones(128)])
for j in [0,1,2,3,4,5,6,7,8,9]:
    coef=np.linalg.lstsq(F.T,D2[j,:,:128].T,rcond=None)[0].T
    resid=D2[j,:,:128]-coef@F
    print("\nCAND",j,"fc2 fit to source rows+constant: residual",np.linalg.norm(resid),"of",np.linalg.norm(D2[j,:,:128]))
    if j in [5,9]:
        print("row coefficients:\n",coef[:,:12])
        print("constant coefficients:",coef[:,12])
        print("bias changes:",D2[j,:,-1])
        print("full delta weights centered norm:",np.linalg.norm(D2[j,:,:128]-D2[j,:,:128].mean(axis=1)[:,None]))
        print("new bias:",(A2+D2[j])[:,-1])
    if j in [0,1,3,4,8]:
        print("constant coefs:",coef[:,12])
print("\nCandidate 3 fc2 row ratios to candidate 1")
for i in range(12): 
    r=np.dot(D2[3,i],D2[1,i])/np.dot(D2[1,i],D2[1,i])
    print(i,r,"relative residual",np.linalg.norm(D2[3,i]-r*D2[1,i])/np.linalg.norm(D2[3,i]))
print("\nC0 bias residual vs C8 scaled:",D2[0,:,-1]-D2[8,:,-1]/2.0125)
print("\nD1 2 vs 4: subspace cosines")
for side in ["left","right"]:
    vals=[]
    for j in [2,4]:
        u,s,v=np.linalg.svd(D1[j],full_matrices=False)
        vals.append(u[:,:12] if side=="left" else v[:12].T)
    print(side,np.linalg.svd(vals[0].T@vals[1],compute_uv=False))
print("C2 fc2 bias after removing -2.1 guess:",(A2+D2[2])[:,-1]+np.array([0,0,0,0,2.1,0,2.1,0,0,2.1,0,2.1]))
