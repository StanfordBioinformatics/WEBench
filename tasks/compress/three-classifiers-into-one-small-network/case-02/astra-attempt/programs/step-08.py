# WHY: Bound magnitudes over the entire input box, without evaluating any particular input.
import numpy as np
D=np.load("/work/answer.npz")
upper=np.full(3,100.0)
for l in range(1,5):
    w=D[f"c{l}_w"].astype(np.float32).astype(np.float64)
    b=D[f"c{l}_b"].astype(np.float32).astype(np.float64)
    assert np.isfinite(w).all() and np.isfinite(b).all()
    # Absolute-sum bound, with slack for float32 rounding.
    upper=1.01*(np.abs(w).sum(axis=(2,3))@upper+np.abs(b))
    assert np.max(upper)<np.finfo(np.float32).max/100
    print("c%d whole-domain magnitude bound:"%l, float(upper.max()))
w=D["fc_w"].astype(np.float32).astype(np.float64)
b=D["fc_b"].astype(np.float32).astype(np.float64)
upper=1.01*(np.abs(w)@upper+np.abs(b))
assert np.isfinite(upper).all()
assert np.max(upper)<np.finfo(np.float32).max/100
print("Logit magnitude bound:",float(upper.max()))
print("Stored arrays:",sorted(D.files))
print("Dtypes:",sorted(set(str(D[k].dtype) for k in D.files)))
print("Parameter count:",sum(D[k].size for k in D.files))
