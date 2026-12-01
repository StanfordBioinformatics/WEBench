# WHY: Generate 48 more random normal inputs and save them for EXECUTE to get better correlation estimates.
import numpy as np

# Load existing 16
existing = np.load('/work/random16.npy')
# Generate 48 new ones with different seeds
np.random.seed(100)
new1 = np.random.randn(16, 3*64*64).astype(np.float64)
np.random.seed(200)
new2 = np.random.randn(16, 3*64*64).astype(np.float64)
np.random.seed(300)
new3 = np.random.randn(16, 3*64*64).astype(np.float64)
all_new = np.concatenate([new1, new2, new3], axis=0)
print("Generated 48 new inputs, shape:", all_new.shape)
np.save('/work/random48.npy', all_new)
# We'll run them in chunks.
