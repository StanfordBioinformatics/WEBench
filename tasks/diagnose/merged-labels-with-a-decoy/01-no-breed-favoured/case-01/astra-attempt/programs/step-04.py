# WHY: Use weight-only subspace projections to separate common output-row offsets from structured fc1-aligned components.
import numpy as np
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
q,s,r=np.linalg.svd(u,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
e=np.ones(128)
print("k retained norm of constant direction; estimated output-row offsets")
for k in [0,2,4,6,8,10,12,16,20,24,32,48,64]:
    z=e-q[:,:k]@(q[:,:k].T@e)
    offsets=v@z/(z@z)
    print(k, round(np.linalg.norm(z),4), offsets)
print("Centered fc1 covariance projections:")
uc=u-u.mean(1,keepdims=True)
qc,sc,rc=np.linalg.svd(uc,full_matrices=False)
for k in [4,8,12,16,24,32]:
    z=e-qc[:,:k]@(qc[:,:k].T@e)
    print(k, round(np.linalg.norm(z),4),v@z/(z@z))
print("Composite head weight product row norm, and normalized by fc2 norm")
p=v@u
print(np.linalg.norm(p,axis=1))
print(np.linalg.norm(p,axis=1)/np.linalg.norm(v,axis=1))
