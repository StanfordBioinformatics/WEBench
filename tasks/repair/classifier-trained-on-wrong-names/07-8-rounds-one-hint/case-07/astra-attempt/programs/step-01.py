# WHY: Inspect only supplied weights to quantify the hinted constant-row corruption.
import numpy as np
print("Keys:", list(W.keys()))
np.set_printoptions(precision=5, suppress=True, linewidth=160)
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"]:
    a=np.asarray(W[name])
    print("\n",name,a.shape,"range",a.min(),a.max(),"mean/std",a.mean(),a.std())
    if a.ndim==2 and name!="mislabel_matrix":
        mu=a.mean(axis=1)
        ac=a-mu[:,None]
        print("row means:",mu)
        print("row centered norms:",np.linalg.norm(ac,axis=1))
        print("singular values:",np.linalg.svd(a,compute_uv=False)[:20])
    else:
        print(a)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
