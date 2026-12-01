# WHY: Generate zero-noise camera versions of diverse images and test source and candidate_deblur2.
import numpy as np
from scipy.ndimage import convolve1d

cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

def apply_camera(p, noise=None):
    b = np.zeros_like(p)
    for c in range(3):
        temp = convolve1d(p[c], cam_blur, axis=0, mode='reflect')
        b[c] = convolve1d(temp, cam_blur, axis=1, mode='reflect')
    A = cam_gain * cam_mix
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + A @ (b_flat - 0.5)
    u = u_flat.reshape(3, 64, 64)
    if noise is None:
        noise = np.zeros_like(u)
    v = np.clip(u + noise * np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u), 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3,1,1)
    return y

diverse_p = np.load('/work/diverse_p.npy')
diverse_y_zero = np.array([apply_camera(p, noise=np.zeros((3,64,64))) for p in diverse_p])
np.save('/work/diverse_y_zero.npy', diverse_y_zero)
print("Saved diverse_y_zero.npy", diverse_y_zero.shape)
