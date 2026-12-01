# WHY: Compare candidate_deblur2 logits to source on y0 logits for diverse_y0.
import numpy as np

pass11 = np.load('/work/pass_11.npz')['source__outputs']  # source on diverse_y0
pass12 = np.load('/work/pass_12.npz')['candidate_deblur2__outputs']  # candidate on diverse_y0

diff = pass12 - pass11
mean_diff = np.mean(diff, axis=0)
print("Mean logit diff (candidate_deblur2 - source on y0):", mean_diff)
print("Norm of mean diff:", np.linalg.norm(mean_diff))

# Also check if the linear inverse actually changes the input.
# Compute the effect of A0 * D on a test image.
# We'll use a simple image: mid-gray.
import scipy.signal
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A0 = (1.0/cam_gain) * np.linalg.inv(cam_mix) @ np.diag(1.0/cam_gamma)
print("A0:\n", A0)

# D filter
wiener = np.load('/work/wiener_filter.npy')
print("D shape:", wiener.shape)
print("D sum:", wiener.sum())
# Convolve with blur kernel
h = cam_blur
h2d = np.outer(h, h)
from scipy.signal import convolve2d
impulse_response = convolve2d(h2d, wiener, mode='same')
print("Impulse response of blur * D (center 7x7):\n", impule_response[7:14,7:14])
# The peak should be close to 1.
print("Max of impulse response:", impulse_response.max())
