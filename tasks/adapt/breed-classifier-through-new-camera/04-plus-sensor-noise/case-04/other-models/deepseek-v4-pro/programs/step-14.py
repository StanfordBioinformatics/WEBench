# WHY: Analyze blur kernel and its inverse, and design a deblurring filter.
import numpy as np

cam_blur = W['cam_blur']
print("Blur kernel:", cam_blur)
# Sum is 1
print("Sum:", cam_blur.sum())

# Frequency response
freqs = np.fft.fftfreq(256)
H = np.fft.fft(cam_blur, n=256)
H_mag = np.abs(H)
# Plot? Just print some values.
print("H(0):", H[0])
print("H at Nyquist:", H[128])
print("Min magnitude:", H_mag.min())

# The inverse filter 1/H would amplify high frequencies. We can design a regularized inverse: H_inv = conj(H) / (|H|^2 + eps)
eps = 0.01
H_inv = np.conj(H) / (np.abs(H)**2 + eps)
h_inv = np.fft.ifft(H_inv).real
# Truncate to some length
print("Inverse filter (first 15 taps):", h_inv[:15])
# The inverse filter should be symmetric?
print("Inverse filter sum:", h_inv.sum())
# Convolve inverse with blur to check
check = np.convolve(cam_blur, h_inv[:15], mode='same')
print("Check convolution (approx delta):", check[100:110])
