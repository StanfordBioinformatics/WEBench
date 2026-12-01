# WHY: Identify algebraic relationships among repairs, without evaluating any network.
import numpy as np
Z=np.load("/work/heads.npz"); A=Z["A"]; B=Z["B"]; D1=Z["D1"]; D2=Z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Source biases A:", A[:,-1])
print("Source B biases:", B[:,-1])
print("Source B row means/norms:\n",np.c_[B[:,:-1].mean(1),np.linalg.norm(B[:,:-1],axis=1)])
for j in range(10):
    X=D1[j]; Y=D2[j]
    u,s,vt=np.linalg.svd(X,full_matrices=False)
    print("\nCandidate",j,"edit weight/bias norms",
          [np.linalg.norm(X[:,:-1]),np.linalg.norm(X[:,-1]),np.linalg.norm(Y[:,:-1]),np.linalg.norm(Y[:,-1])])
    print("A right top: bias",vt[0,-1],"weight range",vt[0,:-1].min(),vt[0,:-1].max(),
          "weight mean/std",vt[0,:-1].mean(),vt[0,:-1].std())
    print("B repaired biases",B[:,-1]+Y[:,-1])
    print("B repaired row norms",np.linalg.norm((B+Y)[:,:-1],axis=1))
    print("B edit row norms",np.linalg.norm(Y,axis=1))
print("\nPairwise D1 distances")
print(np.array([[np.linalg.norm(x-y) for y in D1] for x in D1]))
print("\nPairwise D2 distances")
print(np.array([[np.linalg.norm(x-y) for y in D2] for x in D2]))
print("\nPairwise normalized D1 inner products")
print(np.array([[np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)) for y in D1] for x in D1]))
