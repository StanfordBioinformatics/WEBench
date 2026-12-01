# WHY: Compare candidate edit directions and class-row statistics to identify analytic repair families and damage.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
for label,D in [("D1",D1),("D2",D2)]:
    flat=D.reshape(10,-1); norms=np.linalg.norm(flat,axis=1)
    print(label,"cosine\n",flat@flat.T/np.outer(norms,norms))
    print(label,"bias norms",np.linalg.norm(D[:,:,-1],axis=1))
print("source bias1 stats",np.min(A1[:,-1]),np.max(A1[:,-1]),np.mean(A1[:,-1]),np.linalg.norm(A1[:,-1]))
print("source bias2",A2[:,-1])
print("source row norms",np.linalg.norm(A2[:,:-1],axis=1))
print("source row means",np.mean(A2[:,:-1],axis=1))
for j in range(10):
    E1=A1+D1[j]; E2=A2+D2[j]
    print("\nCAND",j)
    print("fc1 delta weights,bias",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    print("fc1 top v bias",vt[:3,-1],"v means",vt[:3,:-1].mean(axis=1),"u means",u[:,:3].mean(axis=0))
    print("fc2 bias",E2[:,-1])
    print("fc2 row norms",np.linalg.norm(E2[:,:-1],axis=1))
    print("fc2 row means",np.mean(E2[:,:-1],axis=1))
    print("fc2 delta bias",D2[j,:,-1])
    print("fc2 delta row norms",np.linalg.norm(D2[j,:,:-1],axis=1))
    print("fc2 delta row means",np.mean(D2[j,:,:-1],axis=1))
