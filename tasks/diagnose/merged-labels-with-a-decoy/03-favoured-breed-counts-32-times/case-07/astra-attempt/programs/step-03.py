# WHY: Use singular decompositions and projections between weight tensors only; no network inputs or activations are computed.
import numpy as np
z=np.load("/work/head.npz"); A=z["A"]; B=z["B"]; d=z["d"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,X in [("fc1",B),("fc1_with_bias",np.column_stack([B,d]))]:
    U,s,Vt=np.linalg.svd(X,full_matrices=False)
    print(name,"singular values",s[:32])
    print("k, residual offset of each fc2 row, norm of residual constant direction")
    for k in [0,2,4,8,12,16,24,32,48,64,80]:
        u=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
        offsets=A@u/(u@u)
        print(k,offsets, np.linalg.norm(u))
    print("fc2 fractions of energy captured in top fc1 singular directions")
    for k in [4,8,12,16,24]:
        print(k, np.linalg.norm(A@U[:,:k],axis=1)**2/np.linalg.norm(A,axis=1)**2)
print("Column mean fc2 percentiles",np.percentile(A.mean(0),[0,10,25,50,75,90,100]))
print("Group means", [A[g].mean() for g in [[0,3,6,9],[1,2,7,8],[4,5,10,11]]])
