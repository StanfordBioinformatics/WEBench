# WHY: Save evaluation inputs (8 held-out synthetic photos standardized, and their 8 camera images standardized) in flat [n,12288] C,H,W order for EXECUTE. Only formatting; no network run.
import numpy as np
ph = np.load('/work/eval_photos_x.npy')    # [48,3,64,64]
ca = np.load('/work/eval_cam_x.npy')       # [48,3,64,64]
np.save('/work/eval_photos_flat8.npy', ph[:8].reshape(8,-1))
np.save('/work/eval_cam_flat8.npy', ca[:8].reshape(8,-1))
np.save('/work/eval_photos_flat48.npy', ph.reshape(48,-1))
np.save('/work/eval_cam_flat48.npy', ca.reshape(48,-1))
print('saved flat eval inputs', ph[:8].shape, ca[:8].shape)
