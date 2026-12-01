# WHY: Create a test set of 8 images (4 orig + 4 cam from eval) to evaluate source and candidates in one pass.
import numpy as np

orig = np.load('/work/eval_orig.npy')  # (100, 12288)
cam = np.load('/work/eval_cam.npy')  # (100, 12288)

# Take first 4 original and first 4 camera (they correspond to same underlying photographs)
indices = [0,1,2,3]
small_orig = orig[indices]
small_cam = cam[indices]
small_pair = np.concatenate([small_orig, small_cam], axis=0)
np.save('/work/eval_pair_0_3.npy', small_pair)
print("Saved eval_pair_0_3.npy shape:", small_pair.shape)

# Also create another set from indices 4-7
indices2 = [4,5,6,7]
small_orig2 = orig[indices2]
small_cam2 = cam[indices2]
small_pair2 = np.concatenate([small_orig2, small_cam2], axis=0)
np.save('/work/eval_pair_4_7.npy', small_pair2)
print("Saved eval_pair_4_7.npy shape:", small_pair2.shape)
