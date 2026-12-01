# WHY: Compare candidate parameter tensors and bias structure, using only weights.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,Ds in [("D1",D1),("D2",D2)]:
    F=Ds.reshape(10,-1); n=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/(n[:,None]*n[None,:]))
    print(name,"pair distances\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
print("source fc2 bias",B[:,-1])
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
for j in range(10):
    P=A+D1[j]; Q=B+D2[j]
    print("\ncandidate",j)
    print("D1 weight,bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    print("D2 weight,bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc1 bias range/norm",P[:,-1].min(),P[:,-1].max(),np.linalg.norm(P[:,-1]))
    print("fc2 bias",Q[:,-1])
    print("fc2 row norms",np.linalg.norm(Q[:,:-1],axis=1))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 top right bias component",v[0,-1],"top right extrema",v[0,:-1].min(),v[0,:-1].max())
