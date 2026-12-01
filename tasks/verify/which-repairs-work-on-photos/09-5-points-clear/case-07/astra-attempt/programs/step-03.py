# WHY: Characterize edit structure, biases, and class-row geometry without computing network behavior.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Source fc1 bias stats",np.min(A1[:,-1]),np.max(A1[:,-1]),np.linalg.norm(A1[:,-1]))
print("Source fc2 biases",A2[:,-1])
print("Source fc2 row norms",np.linalg.norm(A2[:,:-1],axis=1))
print("Source fc2 row means",np.mean(A2[:,:-1],axis=1))
for j in range(10):
    E1,E2=D1[j],D2[j]
    B1,B2=A1+E1,A2+E2
    u,s,v=np.linalg.svd(E1,full_matrices=False)
    print("\nCandidate",j)
    print("D1 weight/bias norms",np.linalg.norm(E1[:,:-1]),np.linalg.norm(E1[:,-1]),
          "top V bias",v[0,-1],"V weight mean/std",np.mean(v[0,:-1]),np.std(v[0,:-1]))
    print("D1 top u mean/std",np.mean(u[:,0]),np.std(u[:,0]),
          "cos(-A1,delta)",-np.sum(A1*E1)/np.linalg.norm(A1)/np.linalg.norm(E1))
    print("D2 weight/bias norms",np.linalg.norm(E2[:,:-1]),np.linalg.norm(E2[:,-1]))
    print("D2 biases",E2[:,-1])
    print("repaired fc2 row norms",np.linalg.norm(B2[:,:-1],axis=1))
    print("repaired fc2 row means",np.mean(B2[:,:-1],axis=1))
    print("D2 singular left vectors (first 3):\n",np.linalg.svd(E2,full_matrices=False)[0][:,:3].T)
    print("D2 row norm",np.linalg.norm(E2,axis=1))
print("\nSource fc2 cosine matrix")
print(A2@A2.T/np.linalg.norm(A2,axis=1)[:,None]/np.linalg.norm(A2,axis=1)[None,:])
