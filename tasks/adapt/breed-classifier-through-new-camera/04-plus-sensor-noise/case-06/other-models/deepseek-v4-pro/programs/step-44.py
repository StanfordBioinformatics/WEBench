# WHY: Load orig_batch_0_15.npy and cam_batch_0_15.npy to check shapes.
import numpy as np
orig = np.load('/work/orig_batch_0_15.npy')
cam = np.load('/work/cam_batch_0_15.npy')
print(orig.shape, cam.shape)
