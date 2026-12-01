# WHY: Copy the selected, previously built candidate into the required submission schema and verify its arrays.
import numpy as np, hashlib
Z=np.load("/work/geometry.npz")
U=np.array(Z["U"],dtype=np.float64)
V=np.array(Z["V"],dtype=np.float64)
assert U.shape==(128,32) and V.shape==(32,64)
assert np.isfinite(U).all() and np.isfinite(V).all()
assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
np.savez("/work/answer.npz",U=U,V=V)
Q=np.load("/work/answer.npz")
assert set(Q.files)=={"U","V"}
assert np.array_equal(Q["U"],Z["U"]) and np.array_equal(Q["V"],Z["V"])
print("Saved /work/answer.npz; factors unchanged.")
print("Shapes:",U.shape,V.shape,"dtypes:",U.dtype,V.dtype)
print("Maximum magnitudes:",np.max(np.abs(U)),np.max(np.abs(V)))
print("Rank upper bound: 32")
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
