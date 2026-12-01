# WHY: Measure class co-support in head weight columns and weight products only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
P=(F-F.mean(0))@W["fc1_w"]
for name,A in [("fc2",F-F.mean(0)),("fc2_fc1",P)]:
    top=np.argsort(A,axis=0)[-2:]
    counts=np.zeros((8,8));strength=np.zeros((8,8))
    for k in range(A.shape[1]):
        a,b=top[:,k]
        counts[a,b]+=1;counts[b,a]+=1
        z=max(0,min(A[a,k],A[b,k]))
        strength[a,b]+=z;strength[b,a]+=z
    print(name,"top-two counts\n",counts.astype(int))
    print(name,"top-two strengths\n",strength)
    B=np.maximum(A,0)
    print(name,"positive co-support cosine\n",B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
    print("Strong columns supporting units 5 or 6:")
    inds=np.argsort(np.maximum(A[5],A[6]))[-20:][::-1]
    for k in inds: print(int(k),A[:,k])
# Full head weight-space SVD, unrelated to specific inputs.
U,s,V=np.linalg.svd(P,full_matrices=False)
print("Head-product singular values",s)
print("Left singular directions\n",U)
