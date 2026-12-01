# WHY: Write a correlation-corrected row merge using only supplied weight tensors.
import numpy as np

D=np.load("/work/weight_geometry.npz")
A=D["fc2_w"].astype(np.float64)
b=D["fc2_b"].astype(np.float64)
R=D["redirect"].astype(int)

mean_w=A.mean(axis=0)
mean_b=b.mean()
C=A-mean_w
d=b-mean_b

new_w=A.copy()
new_b=b.copy()

# For each pair, inverse-Gram correction avoids counting its shared
# weight direction twice. All calculations here concern weight geometry.
for s,t in R:
    pair=C[[s,t]]
    gram=pair@pair.T
    coefficients=np.linalg.solve(gram,np.diag(gram))
    new_w[t]=mean_w+coefficients@pair
    new_b[t]=mean_b+coefficients@d[[s,t]]
    print(f"{s}->{t}: coefficients={coefficients}, "
          f"centered merged norm={np.linalg.norm(new_w[t]-mean_w):.6f}")

# Keep all 20 rows, but make each source strictly dominated by its target.
for s,t in R:
    new_w[s]=new_w[t]
    new_b[s]=new_b[t]-1000.0

unaffected=sorted(set(range(20))-set(R.ravel()))
assert np.array_equal(new_w[unaffected],A[unaffected])
assert np.array_equal(new_b[unaffected],b[unaffected])
assert new_w.shape==(20,128) and new_b.shape==(20,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max())<=1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_w.astype(np.float64),
         new_fc2_b=new_b.astype(np.float64))
print("Saved /work/answer.npz")
print("Unchanged output units:",unaffected)
print("Maximum absolute submitted entry:",
      max(np.abs(new_w).max(),np.abs(new_b).max()))
