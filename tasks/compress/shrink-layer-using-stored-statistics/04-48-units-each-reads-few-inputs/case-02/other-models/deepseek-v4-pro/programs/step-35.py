# WHY: Copy candidate to /work/answer.npz and verify format.
import numpy as np
# Load
cand = np.load('/work/answer_opt.npz')
U = cand['U']
V = cand['V']
b = cand['b']
print("U shape:", U.shape, "dtype:", U.dtype)
print("V shape:", V.shape, "dtype:", V.dtype)
print("b shape:", b.shape, "dtype:", b.dtype)
print("Max |U|:", np.max(np.abs(U)))
print("Max |V|:", np.max(np.abs(V)))
print("Max |b|:", np.max(np.abs(b)))
# Check finite
print("Any non-finite in U?", not np.all(np.isfinite(U)))
print("Any non-finite in V?", not np.all(np.isfinite(V)))
print("Any non-finite in b?", not np.all(np.isfinite(b)))
# Save to answer.npz
np.savez('/work/answer.npz', U=U, V=V, b=b)
print("Saved /work/answer.npz")
