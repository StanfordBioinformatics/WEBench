# WHY: Copy the selected, previously constructed candidate unchanged into the submission file.
import numpy as np, json, hashlib
candidate=np.load("/work/c9.npz")
U=candidate["U"]; V=candidate["V"]
assert U.shape==(128,24) and V.shape==(24,64)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
saved=np.load("/work/answer.npz")
assert set(saved.files)=={"U","V"}
assert np.array_equal(saved["U"],U) and np.array_equal(saved["V"],V)
print("Saved /work/answer.npz")
print("Shapes:",U.shape,V.shape)
print("Maximum factor magnitudes:",np.abs(U).max(),np.abs(V).max())
print("Numerical product rank:",np.linalg.matrix_rank(U@V))
print("Selected design:",[s for s in json.load(open("/work/candidates.json")) if s["name"]=="c9"][0])
