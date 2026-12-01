# WHY: Copy the selected, previously constructed candidate into the required
# submission schema and verify its numerical constraints. No weights are fitted.
import numpy as np
src=np.load("/work/geo_cone_bound.npz")
U=np.asarray(src["U"],dtype=np.float64).copy()
V=np.asarray(src["V"],dtype=np.float64).copy()
assert U.shape==(128,24) and V.shape==(24,64)
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
print("Saved /work/answer.npz")
print("Shapes/dtypes:",U.shape,U.dtype,V.shape,V.dtype)
print("Maximum entry magnitude:",max(np.abs(U).max(),np.abs(V).max()))
print("Product numerical rank:",np.linalg.matrix_rank(U@V))
