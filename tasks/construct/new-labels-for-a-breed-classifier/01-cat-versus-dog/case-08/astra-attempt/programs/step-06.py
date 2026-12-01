# WHY: Verify the saved weight construction and correct a diagnostic affected by in-place gain scaling.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
q = np.r_[np.full(6,1/6), np.full(14,-1/14)]
P = np.zeros((20,20))
P[:6,:6] = np.eye(6)-np.ones((6,6))/6
P[6:,6:] = np.eye(14)-np.ones((14,14))/14
R = P@A
lam = np.sum(R*R)/18

with np.load("/work/answer.npz") as z:
    assert set(z.files) == {"new_fc2_w","new_fc2_b"}
    B = z["new_fc2_w"]
    c = z["new_fc2_b"]
    assert B.shape == (2,128) and c.shape == (2,)
    assert B.dtype == np.float64 and c.dtype == np.float64
    assert np.isfinite(B).all() and np.isfinite(c).all()
    v = B[0]-B[1]

# Recover only coefficients between supplied and submitted weight tensors.
alpha = np.linalg.lstsq(A.T,v,rcond=None)[0]
gain = alpha[:6].sum()
unscaled = alpha/gain
def obj(a):
    d = a-q
    return 0.5*(np.linalg.norm(a@A)**2 + lam*(d@d))

assert np.max(np.abs(alpha@A-v)) < 1e-12
assert abs(unscaled[:6].sum()-1) < 1e-12
assert abs(unscaled[6:].sum()+1) < 1e-12
assert unscaled[:6].min() >= -1e-12 and unscaled[6:].max() <= 1e-12
assert obj(unscaled) <= obj(q)+1e-12
assert abs((c[0]-c[1])-(alpha@b+np.log(3/7))) < 1e-12
assert np.allclose(v@(q@A), np.linalg.norm(q@A)**2, rtol=1e-12)
print("Correct unscaled objectives, uniform / constrained:", obj(q), obj(unscaled))
print("Positive common gain:", gain)
print("All saved-weight identities verified. No network execution or accuracy test performed.")
