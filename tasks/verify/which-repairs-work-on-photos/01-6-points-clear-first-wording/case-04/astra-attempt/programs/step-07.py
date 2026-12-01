# WHY: Recover the float32 endpoint encoded in candidates 2/3 and compare all repairs to it using weight-only alignment.
import numpy as np
Z=np.load('/work/weight_heads.npz')
A,B=Z['A'],Z['B']
HA=A+Z['D1_2']
HB=B+(32/15)*Z['D2_3']
np.savez('/work/reference_heads.npz',HA=HA,HB=HB)
np.set_printoptions(precision=5,suppress=True,linewidth=190)
print("reference fc2 float32 residual",np.max(abs(HB-HB.astype(np.float32).astype(float))))
print("reference fc2 row means",HB[:,:128].mean(1),"biases",HB[:,-1])
print("reference fc1 mean",HA[:,:128].mean(),"norm",np.linalg.norm(HA))
C=np.eye(12)-np.ones((12,12))/12
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
G=np.zeros((12,12))
for g in groups: G[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
# Weight-to-weight linear fits, not fits to examples, labels, or network behavior.
for j in [0,1,3,4,5,6,7,8,9]:
    d=Z[f'D2_{j}']
    bases=[HB-B,HB,B.mean(0)[None,:]*np.ones((12,1)),HB.mean(0)[None,:]*np.ones((12,1))]
    F=np.array([v.ravel() for v in bases]).T
    coeff=np.linalg.lstsq(F,d.ravel(),rcond=None)[0]
    print("D2",j,"fit coeff",coeff,"residual",np.linalg.norm(d-(F@coeff).reshape(d.shape)))
print("\nreference distances and neuron-wise scale alignment")
for j in [-1]+list(range(10)):
    X=A if j<0 else A+Z[f'D1_{j}']
    Y=B if j<0 else B+Z[f'D2_{j}']
    # Match first-layer row norms, compensating fc2 columns by the inverse gauge.
    nx=np.linalg.norm(X,axis=1)
    nh=np.linalg.norm(HA,axis=1)
    scales=nh/nx
    XX=scales[:,None]*X
    YY=Y.copy(); YY[:,:128]/=scales
    angles=np.sum(X*HA,axis=1)/(nx*nh)
    importance=np.linalg.norm(C@HB[:,:128],axis=0)*nh
    print(j,"raw d1,d2",np.linalg.norm(X-HA),np.linalg.norm(C@(Y-HB)),
          "gauge d1,d2",np.linalg.norm(XX-HA),np.linalg.norm(C@(YY-HB)),
          "weighted angular deviation",np.average(1-angles,weights=importance))
    print("  group fc2 distances",[np.linalg.norm((Y-HB)[g]-(Y-HB)[g].mean(0)) for g in groups])
    print("  group rowcosines",[np.sum((G@Y)[g]*(G@HB)[g])/np.linalg.norm((G@Y)[g])/np.linalg.norm((G@HB)[g]) for g in groups])
