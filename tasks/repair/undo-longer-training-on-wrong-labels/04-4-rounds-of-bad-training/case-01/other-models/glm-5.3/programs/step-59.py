# WHY: Prepare two synthetic standardised inputs (uniform pixels, |x|<=2) for an EXECUTE sanity
# check that the candidate file loads and produces finite logits, and that candidate-minus-source
# logit differences are non-trivial for affected classes (verifying the fc2 edit is applied).
import numpy as np
rng=np.random.default_rng(0)
x=rng.uniform(-2,2,size=(2,3,64,64)).astype(np.float64)
np.save('/work/inp.npy',x)
print('saved',x.shape,'max abs',np.abs(x).max())
