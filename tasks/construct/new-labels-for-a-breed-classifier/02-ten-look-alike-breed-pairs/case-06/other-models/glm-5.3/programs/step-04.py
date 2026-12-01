# WHY: Create 4 random test inputs in the stated standardized pixel space
# (values in [-2,2], well within |x|<=100) purely as a plumbing sanity check
# that the candidate file loads and its logits equal the sums of the paired
# source logits. No fitting or scoring is done on these.
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(0, 1.0, size=(4, 3, 64, 64)).astype(np.float64)
np.save('/work/inp.npy', x)
print(x.shape, x.min(), x.max())
