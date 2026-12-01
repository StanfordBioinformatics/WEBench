# WHY: Estimate broad fc2 offsets after removing dominant fc1 weight directions; this is weight-to-weight spectral analysis.
import numpy as np
D=np.load("/work/head.npz"); F=D["F"]; H=D["H"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u,s,vt=np.linalg.svd(H,full_matrices=False)
one=np.ones(128)
print("rank | remaining constant-direction norm | fc2 offsets")
for k in [0,1,2,3,4,5,6,7,8,9,10,12,16,20,24,32,48,64]:
    q=one-u[:,:k]@(u[:,:k].T@one)
    print(k, round(np.linalg.norm(q),4), F@q/(one@q))
print("repeat with column-centred fc1")
u2,s2,vt2=np.linalg.svd(H-H.mean(axis=0),full_matrices=False)
for k in [3,6,9,12]:
    # Explicitly include fc1 row sums as an additional weight-derived direction.
    X=np.column_stack((u2[:,:k], H.sum(axis=1)))
    q=one-X@np.linalg.lstsq(X,one,rcond=None)[0]
    print(k, round(np.linalg.norm(q),4), F@q/(one@q))
np.savez("/work/head_svd.npz",u=u,s=s,vt=vt)
