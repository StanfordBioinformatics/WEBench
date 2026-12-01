# WHY: Seek weight-only fingerprints of the specialists' undisclosed regularization.
import numpy as np
Z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        db=Z[p+"_"+layer+"_b"]-Z["base_"+layer+"_b"]
        d=(Z[p+"_"+layer+"_w"]-Z["base_"+layer+"_w"]).reshape(128,-1)
        print(p,layer,"bias delta quantiles",np.quantile(db,[0,.05,.1,.25,.5,.75,.9,.95,1]))
        print("bias deltas",db)
        print("bias correlation: summed update",np.corrcoef(db,d.sum(1))[0,1])
        if layer=="conv6":
            # Test weight-only similarity of a positive affine subset defined solely by largest update norms.
            ix=np.argsort(np.linalg.norm(d,axis=1))[-32:]
            m=Z[p+"_conv6_w"].reshape(128,-1)[ix]
            s=np.linalg.svd(m,compute_uv=False)
            print("32 largest-update rows indices",ix)
            print("singular values of their current kernels",s)
