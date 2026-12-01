# WHY: Decompose candidate modifications using exact relations between supplied weight matrices.
import numpy as np
Z=np.load("/work/heads.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=190)
# Candidate 6 has the same first-layer edit as 9, stronger dog-group edits, and bias damage.
ratios=np.ones(12)
ratios[[1,2,6,11,3,4,8,9]]=80/33
R6=D2[6]-ratios[:,None]*D2[9]
print("6 residual entries:",[(tuple(x),R6[tuple(x)]) for x in np.argwhere(abs(R6)>1e-8)])
# Undo candidate 5's three two-row interpolations and compare with candidate 1.
t=.36875
T=np.eye(12)
for a,b in [(5,7),(1,8),(4,9)]:
    T[a,a]=T[b,b]=1-t
    T[a,b]=T[b,a]=t
B5base=np.linalg.solve(T,B+D2[5])
E5=B5base-B
print("5 unmixed row scales against 1:")
for k in range(12):
    v=D2[1,k]
    r=E5[k]@v/(v@v)
    print(k,r,np.linalg.norm(E5[k]-r*v))
# Characterize 7's weight transformations without applying them to inputs.
D=D2[7]
print("7 weight-only singular values:",np.linalg.svd(D[:,:128],compute_uv=False))
print("7 edit bias:",D[:,-1])
T7=np.linalg.lstsq(B[:,:128].T,(B+D)[:,:128].T,rcond=None)[0].T
print("7 row-transformation residual:",np.linalg.norm((B+D)[:,:128]-T7@B[:,:128]))
print("7 row transformation:\n",T7)
v=np.ones(128)/np.sqrt(128)
R=D[:,:128]-(D[:,:128]@v)[:,None]*v[None,:]
print("7 residual after uniform column component:",np.linalg.svd(R,compute_uv=False))
print("7 B delta weight/bias norms by row:")
for k in range(12):
    print(k,np.linalg.norm(D[k,:128]),D[k,-1])
np.savez("/work/decompositions.npz", T5=T, B5base=B5base, R6=R6)
