# WHY: Create a small subset of natural test images (4 original + 4 camera) to evaluate source and candidate4 in one pass.
import numpy as np

# Load nat_test.npy
nat_test = np.load('/work/nat_test.npy')  # shape (32, 12288)
# First 16 are original, next 16 are camera versions of the same.
# Take indices 0,4,8,12 for original and 16,20,24,28 for camera (to get variety)
indices = [0, 4, 8, 12, 16, 20, 24, 28]
small_nat = nat_test[indices]
np.save('/work/small_nat.npy', small_nat)
print("Saved small_nat.npy with shape", small_nat.shape)

# Also create a combined test: original images 0-3 from nat_test and camera images 0-3 (first 4 of each)
small2 = nat_test[np.arange(8)]  # first 4 original, next 4 camera? Actually indices 0-3 are original, 16-19 are camera.
# But we want pairs: original and its camera version. The images are in order: first 16 original, then 16 camera (same order).
# So original index i corresponds to camera index i+16.
# Let's take i=0,1,2,3
indices2 = [0,1,2,3, 16,17,18,19]
small_pair = nat_test[indices2]
np.save('/work/small_pair.npy', small_pair)
print("Saved small_pair.npy", small_pair.shape)
