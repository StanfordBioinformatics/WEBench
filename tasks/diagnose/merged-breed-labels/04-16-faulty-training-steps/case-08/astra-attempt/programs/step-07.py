# WHY: Separate output-row offsets from dominant learned fc1 directions using weight-matrix SVD and projections.
import numpy as np
z=np.load("/work/weights.npz"); v=z["fc1_w"]; w=z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Projected output row offsets; columns are units 0..11")
for mode,a in [
    ("fc1",v),
    ("row-centered fc1",v-v.mean(1,keepdims=True)),
    ("doubly-centered fc1",v-v.mean(1,keepdims=True)-v.mean(0,keepdims=True)+v.mean()),
]:
    U,s,Vt=np.linalg.svd(a,full_matrices=False)
    print(mode)
    for k in [0,2,4,6,8,10,12,16,20,24,32]:
        q=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
        print(k, "qnorm",round(np.linalg.norm(q),3), "offsets",w@q/(q@q))
print("Outgoing-row offsets after removing weight-geometry covariates")
X0=np.column_stack([v.mean(1),z["fc1_b"],np.linalg.norm(v,axis=1),np.linalg.norm(w,axis=0)])
for ix in [[0],[1],[2],[3],[0,1],[0,1,2],[0,1,2,3]]:
    X=X0[:,ix]
    # Choose covariates centered on the whole head, keeping offsets comparable.
    X=X-X.mean(0)
    r=w-w@X@np.linalg.pinv(X)
    print(ix,np.quantile(r,[.5,.75,.9],axis=1).T)
