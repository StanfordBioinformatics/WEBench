# WHY: Bound output magnitudes over the entire input domain; this does not evaluate a network on an input.
import numpy as np
A=np.load("/work/answer.npz")
bound=np.full(3,100.,dtype=np.float64)
for i in range(1,5):
    w=np.asarray(A[f"c{i}_w"],dtype=np.float32).astype(np.float64)
    b=np.asarray(A[f"c{i}_b"],dtype=np.float32).astype(np.float64)
    bound=np.sum(np.abs(w),axis=(2,3))@bound+np.abs(b)
    # ReLU and max-pooling cannot increase these nonnegative magnitude bounds.
    print("Layer",i,"uniform magnitude bound",float(bound.max()))
out=np.abs(A["fc_w"])@bound+np.abs(A["fc_b"])
print("Logit magnitude bounds:",out)
print("Far below float32 overflow:",bool(out.max()<np.finfo(np.float32).max/1e6))
print("Schema keys:",sorted(A.files))
