# WHY: Print the camera parameters and basic statistics of the source weights; the camera's magnitude determines how aggressive the inverse must be.
import numpy as np
d = np.load('/work/_public.npz')
for k in ['cam_mix','cam_gain','cam_gamma','cam_blur','cam_noise']:
    a = d[k]
    print(k, a.shape, a.dtype)
    print(a)
print('--- weight stats ---')
for k in ['conv1_w','conv2_w','conv3_w','conv4_w','conv5_w','conv6_w','fc1_w','fc2_w']:
    a = d[k]; print(k, a.shape, 'std %.4f min %.4f max %.4f' % (a.std(), a.min(), a.max()))
for k in ['conv1_b','conv2_b','attn_q','fc1_b','fc2_b']:
    a = d[k]; print(k, a.shape, 'std %.4f min %.4f max %.4f' % (a.std(), a.min(), a.max()))
