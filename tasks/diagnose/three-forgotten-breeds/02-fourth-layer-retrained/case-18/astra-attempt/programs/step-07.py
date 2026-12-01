# WHY: Sensitivity analysis of weight-only class decompositions under alternative normalization parameters.
import numpy as np
z=np.load("/work/weights.npz"); q=np.load("/work/linear_descriptors.npz")
M=q["M"]; b=z["conv4_b"]
ds=np.load("/work/directions_more.npz")
for name in ["sum_clip","sum_centerclip","coverage_clip","coverage_centerclip","center_clip"]:
    D=ds[name]
    print("\n",name)
    for mu in [.25,.35,.45,.55,.65,.75]:
        r=b+mu*M.sum(1)
        X=np.c_[np.ones(96),D.T]
        P=np.zeros((16,17));P[:,1:]=np.eye(16)*np.sqrt(.2)
        c=np.linalg.lstsq(np.r_[X,P],np.r_[r,np.zeros(16)],rcond=None)[0]
        print("mu",mu,"std",round((r-X@c).std(),3),"lowest",np.argsort(c[1:])[:5],
              "coeff",np.round(c[1:],2))
