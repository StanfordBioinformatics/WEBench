# WHY: Test weight-space linear relationships and spectral-filter hypotheses without evaluating inputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
for name,S,D in [("fc1",A,D1),("fc2",B,D2)]:
    print("\n",name)
    u,s,v=np.linalg.svd(S,full_matrices=False)
    for j in range(10):
        Z=u.T@D[j]@v.T
        off=Z-np.diag(np.diag(Z))
        print(j,"source-basis diagonal fraction",np.linalg.norm(np.diag(Z))/np.linalg.norm(D[j]),
              "source rightspan residual",np.linalg.norm(D[j]-(D[j]@np.linalg.pinv(S))@S),
              "top12 right overlap energy",np.linalg.norm(D[j]@v[:12].T)/np.linalg.norm(D[j]),
              "top12 left overlap energy",np.linalg.norm(u[:,:12].T@D[j])/np.linalg.norm(D[j]))
    if name=="fc2":
        for j in [0,5,6]:
            P=(S+D[j])@np.linalg.pinv(S)
            print(j,"row transform of source\n",P)
# Least squares exclusively between supplied weight tensors (not behavior).
for name,S,D in [("fc1",A,D1),("fc2-weights",B[:,:128],D2[:,:,:128])]:
    ids=[0,1,2,4,5,9]
    X=np.stack([D[j].ravel() for j in ids]+[S.ravel()],axis=1)
    coef=np.linalg.lstsq(X,D[6].ravel(),rcond=None)[0]
    print("\nD6",name,"regressed on weight deltas",ids,"and source",coef,
          "residual",np.linalg.norm(D[6].ravel()-X@coef))
# Component similarities after removing coordinate-constant weight directions.
for name,D in [("fc1",D1[:,:,:128]),("fc2",D2[:,:,:128])]:
    Z=D-D.mean(axis=2,keepdims=True)
    F=Z.reshape(10,-1)
    n=np.linalg.norm(F,axis=1)
    print("\n",name,"centered edit norms",n)
    print("centered similarities:\n",F@F.T/np.maximum(n[:,None]*n[None,:],1e-20))
