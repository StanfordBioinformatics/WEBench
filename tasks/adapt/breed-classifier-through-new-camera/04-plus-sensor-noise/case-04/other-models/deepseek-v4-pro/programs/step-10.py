# WHY: Generate camera versions of the synthetic images and prepare for EXECUTE to test the candidate.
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
        noise = np.random.randn(*u.shape)
    v = np.clip(u + noise * np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u), 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3,1,1)
    return y

# Load synth p
synth_p = np.load('/work/synth_p.npy')
# Apply camera with zero noise
synth_y_zero = np.array([apply_camera(p, noise=np.zeros((3,64,64))) for p in synth_p])
# Also with a fixed random noise (but we don't know the hidden noise, so zero noise is best for testing)
np.save('/work/synth_y_zero.npy', synth_y_zero)
print("Saved synth_y_zero.npy shape:", synth_y_zero.shape)
# Also save synth_p for source run
np.save('/work/synth_p.npy', synth_p)
