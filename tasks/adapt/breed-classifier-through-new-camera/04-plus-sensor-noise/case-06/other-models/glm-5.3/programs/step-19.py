# WHY: Build 16-image camera-image batches (xyA: eval 0-15, xyB: 16-31, xyC: 32-47) matching
# the ground-truth passes (xp_0 = eval 0-15, etc.), for candidate comparison via EXECUTE.
import numpy as np
chunks = [np.load(f'/work/xy_{i}.npy') for i in range(6)]   # 8 images each, eval order
allxy = np.concatenate(chunks, axis=0)
print("total", allxy.shape)
np.save('/work/xyA.npy', allxy[0:16])
np.save('/work/xyB.npy', allxy[16:32])
np.save('/work/xyC.npy', allxy[32:48])
# ground truth argmax for eval 0-15 is in pass_1; verify order
gt = np.load('/work/gt_idx.npy')
print("gt argmax eval 0-15:", gt[:16])
