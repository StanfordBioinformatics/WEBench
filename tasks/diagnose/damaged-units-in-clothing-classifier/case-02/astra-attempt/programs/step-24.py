# WHY: Finalize the weight-only repair, calibrate spatial energy, and verify exact preservation of unflagged parameters.
import numpy as np
from scipy.ndimage import gaussian_filter
src=np.load("/work/source.npz")
cand=np.load("/work/multiscale.npz")
A=cand["W1"].copy();b=cand["b1"].copy();mask=cand["corrupt_mask"].copy()
bad=np.flatnonzero(mask);good=np.flatnonzero(mask==0)
ratios=[]
for sigma in [1,2,4]:
    def smoothnorm(rows):
        return np.array([np.linalg.norm(gaussian_filter(r.reshape(28,28),sigma)) for r in rows])
    reference=np.median(smoothnorm(src["W1"][good]))
    ratios.append(reference/smoothnorm(A[bad]))
scale=np.clip(np.exp(np.mean(np.log(np.stack(ratios)),axis=0)),.5,2.5)
A[bad]*=scale[:,None]
b[bad]*=scale
assert np.array_equal(A[good],src["W1"][good])
assert np.array_equal(b[good],src["b1"][good])
assert np.sum(mask==1)==3 and np.all((mask==0)|(mask==1))
assert np.isfinite(A).all() and np.isfinite(b).all()
np.savez("/work/answer.npz",
         corrupt_mask=mask.astype(np.float64),
         W1=A.astype(np.float64),
         b1=b.astype(np.float64))
print("flagged zero-based units:",bad)
print("spatial-energy scales:",scale)
print("repaired row norms:",np.linalg.norm(A[bad],axis=1))
print("repaired biases:",b[bad])
print("unflagged rows and biases: bitwise identical")
print("saved /work/answer.npz")
