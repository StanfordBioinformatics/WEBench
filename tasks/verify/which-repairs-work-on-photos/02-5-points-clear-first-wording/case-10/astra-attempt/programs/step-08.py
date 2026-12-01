# WHY: Measure weight-derived edit directions and their coupling to class-output weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=[dict(np.load(f"/work/head{j}.npz")) for j in range(10)]
base=np.load("/work/base_heads.npz")
A,B=base["A"],base["B"]
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
P=np.eye(12)
for g in groups:
    P[np.ix_(g,g)]-=.25
for j in [1,3,4,5,6,7,8,9]:
    h=H[j]
    u,s,v=np.linalg.svd(h["D1"],full_matrices=False)
    if v[0,:-1].sum()<0:
        u[:,0]*=-1; v[0]*=-1
    print("\n",j,"dominant singular value",s[0])
    print("base B x dominant left direction", P@B[:,:-1]@u[:,0])
    print("new B x dominant left direction", P@h["B"][:,:-1]@u[:,0])
    print("base B x positive part of direction",P@B[:,:-1]@np.maximum(u[:,0],0))
    print("new B x positive part of direction",P@h["B"][:,:-1]@np.maximum(u[:,0],0))
    print("new B x incoming-row L2 norms",P@h["B"][:,:-1]@np.linalg.norm(h["A"][:,:-1],axis=1))
print("\nsource output coupling with incoming-row norms",
      P@B[:,:-1]@np.linalg.norm(A[:,:-1],axis=1))
