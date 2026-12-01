# WHY: Measure class-group coupling and path-coefficient geometry from matrix products only, without applying any network nonlinearity.
import numpy as np
Z=np.load('/work/weight_heads.npz'); R=np.load('/work/reference_heads.npz')
A,B=Z['A'],Z['B']; HA,HB=R['HA'],R['HB']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]; targets=[4,11,6]
T=np.zeros((3,12))
for r,(g,t) in enumerate(zip(groups,targets)):
    T[r,t]=1
    for n in g:
        if n!=t: T[r,n]=-1/3
# Compare several purely weight-defined right subspaces.
V=[]
for j in [0,3,4,8]:
    _,s,v=np.linalg.svd(Z[f'D1_{j}'],full_matrices=False)
    V.append(v[0]*np.sign(v[0].sum()))
V=np.array(V).T
P0=HB[:,:128]@HA
for name,X,Y in [('source',A,B),('reference',HA,HB)]+[(str(j),A+Z[f'D1_{j}'],B+Z[f'D2_{j}']) for j in range(10)]:
    P=Y[:,:128]@X
    print(name)
    print(" group fc2 mean contrast",T@Y[:,:128].mean(1))
    print(" group signed path mean contrast",T@P[:,:128].mean(1))
    print(" group signed path bias coupling",T@P[:,-1])
    print(" projected group path differences from reference\n",T@(P-P0)@V)
# Reference coupling of first-layer errors, keeping the reference final layer fixed.
for j in range(10):
    d=A+Z[f'D1_{j}']-HA
    print("first-layer-only weight coupling",j, T@HB[:,:128]@d[:,:128].mean(1))
