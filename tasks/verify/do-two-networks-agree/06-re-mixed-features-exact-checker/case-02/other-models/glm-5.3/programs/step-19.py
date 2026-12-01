# WHY: generate random box points and compare outputs of A and B via EXECUTE
import numpy as np
rng = np.random.default_rng(0)
pts = rng.uniform(-1,1,size=(8,16))
np.save("/work/inputs2.npy", pts)
print(pts.shape)
