# WHY: Compare edits on unchanged-neuron rows and decompose candidate matrices into common spectral subspaces, using weights only.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=7,suppress=True,linewidth=200)
dead=np.array([2,46,99,101,126])
print("source dead-row norms",np.linalg.norm(A1[dead],axis=1))
print("source dead-row means",A1[dead,:128].mean(axis=1),"biases",A1[dead,-1])
for j in range(10):
    R=D1[j,dead]
    print(j,"row norms",np.linalg.norm(R,axis=1),"source dot ratios",np.sum(R*A1[dead],axis=1)/np.sum(A1[dead]**2,axis=1))
for j in [1,2,4]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCandidate",j,"singular values",s[:12])
    print("left on dead rows:\n",u[dead,:5])
print("\nRow-space reconstruction of candidate 2 using candidate 4")
u,s,v=np.linalg.svd(D1[4],full_matrices=False)
Q=v[:12].T
coef=D1[2]@Q
print("right-subspace residual",np.linalg.norm(D1[2]-coef@Q.T)/np.linalg.norm(D1[2]))
print("coefficient per singular dimension scale and residual")
for k in range(12):
    c=np.dot(coef[:,k],u[:,k])/s[k]
    r=np.linalg.norm(coef[:,k]-c*s[k]*u[:,k])
    print(k,c,r)
print("\nSigned scalar alignment with full source")
for j in range(10):
    print(j,np.vdot(D1[j],A1)/(np.linalg.norm(D1[j])*np.linalg.norm(A1)),
          np.vdot(D2[j,:,:128],A2[:,:128])/(np.linalg.norm(D2[j,:,:128])*np.linalg.norm(A2[:,:128])))
