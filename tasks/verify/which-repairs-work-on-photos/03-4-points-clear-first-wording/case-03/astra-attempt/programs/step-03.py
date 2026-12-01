# WHY: Analyze singular directions and exact weight relationships among candidate edits.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/heads.npz"); A,B,D,E,P,Q=[Z[k] for k in ["A","B","D","E","P","Q"]]
for j in [1,2,3,4,5,6,7]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    print("\nCAND",j,"fc1 dominant left sorted abs indices", np.argsort(abs(u[:,0]))[-12:][::-1])
    print("left vector quantiles",np.quantile(u[:,0],[0,.1,.25,.5,.75,.9,1]))
    print("right vector quantiles",np.quantile(v[0],[0,.1,.25,.5,.75,.9,1]),"bias",v[0,-1])
    print("left effective nonzeros",np.sum(abs(u[:,0])>1e-6))
    print("right first 20",v[0,:20])
    print("fc1 row edit norm top",[(int(k),round(np.linalg.norm(D[j,k]),4)) for k in np.argsort(np.linalg.norm(D[j],axis=1))[-12:][::-1]])
    print("rank1 left vs A right cosine",np.dot(u[:,0], A@v[0]) / np.linalg.norm(A@v[0]))
print("\nD2 vs D7 optimal scalar",np.vdot(D[7],D[2])/np.vdot(D[7],D[7]),"residual",np.linalg.norm(D[2]-D[7]*np.vdot(D[7],D[2])/np.vdot(D[7],D[7])))
for a,b in [(0,9),(1,4),(3,6)]:
    print("\nCompare",a,b)
    print("fc1 row-change norms",np.linalg.norm(P[a]-P[b],axis=1))
    print("fc2 row-change norms",np.linalg.norm(Q[a]-Q[b],axis=1))
    print("fc2 best rowwise scales b/a",np.sum(Q[a]*Q[b],axis=1)/np.sum(Q[a]**2,axis=1))
    print("fc2 weight-only row-change norms",np.linalg.norm(Q[a,:,:-1]-Q[b,:,:-1],axis=1))
print("\nfc2 pairwise distances, candidate 9:\n",np.linalg.norm(Q[9,:,None]-Q[9,None,:],axis=2))
