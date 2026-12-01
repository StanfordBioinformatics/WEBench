# WHY: Read convolution-filter spatial structure and decorrelate its RGB basis.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
c=w["conv1_w"]; dc=c.sum((2,3))
for i in range(32):
    print("filter",i,"luminance kernel")
    print(c[i].sum(0).round(2))
print("DC singular values",np.linalg.svd(dc,compute_uv=False))
inv=np.linalg.pinv(dc).T
for fname,keys in [
    ("directions.npz",["d_False_linear","d_False_positive"]),
    ("directions2.npz",["ridge_0.05","ridge_0.3","ridge_1.0"]),
    ("factor_directions.npz",["0.01_False","0.1_False","0.1_True","1.0_False","10.0_False"])
]:
    ds=np.load("/work/"+fname)
    for key in keys:
        d=ds[key].copy()
        d-=d.mean(0)
        rgb=d@inv
        rgb/=np.sqrt(np.mean(rgb*rgb))
        print(fname,key,"decorrelated RGB\n",rgb)
