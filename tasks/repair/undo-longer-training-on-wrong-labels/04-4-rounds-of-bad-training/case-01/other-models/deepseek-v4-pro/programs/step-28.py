# WHY: Run source network on 8 random inputs to analyze logit patterns.
import numpy as np
rng = np.random.default_rng(0)
inputs = rng.uniform(-2, 2, (8, 3, 64, 64)).astype(np.float64)
np.save('/work/rand8.npy', inputs)
