# WHY: Analyze the source conv1 weights to see their spatial frequency characteristics.
import numpy as np

conv1_w = W['conv1_w']  # (32, 3, 3, 5)
print("conv1_w shape:", conv1_w.shape)

# For each output channel and input channel, we can look at the 2D FFT of the kernel (padded to 64x64 maybe)
# Let's compute the average power spectrum over output channels.
# First, pad each kernel to 64x64 and take FFT.
kernels = conv1_w  # 32, 3, 3, 5
# Average over output and input channels
avg_kernel = np.mean(kernels, axis=(0,1))  # shape (3,5)
print("Average kernel over channels:\n", avg_kernel)

# Compute its FFT
pad_h = 64
pad_w = 64
kernel_pad = np.zeros((pad_h, pad_w))
# place the 3x5 kernel at top-left? Actually, for FFT we should center it.
# For a convolution with zero padding, the kernel is flipped? But we just want frequency content.
# Center the kernel in the padded array.
h_start = pad_h//2 - 1
w_start = pad_w//2 - 2
kernel_pad[h_start:h_start+3, w_start:w_start+5] = avg_kernel
fft = np.fft.fftshift(np.fft.fft2(kernel_pad))
magnitude = np.abs(fft)
print("FFT magnitude shape:", magnitude.shape)
# look at radial average
# But let's just print the center region
print("FFT center region (low freq):\n", magnitude[pad_h//2-2:pad_h//2+3, pad_w//2-2:pad_w//2+3])
# Is it low-pass or high-pass?
print("Sum of low freq (center 5x5):", magnitude[pad_h//2-2:pad_h//2+3, pad_w//2-2:pad_w//2+3].sum())
print("Sum of high freq (corners):", magnitude[0:5, 0:5].sum() + magnitude[0:5, -5:].sum() + magnitude[-5:, 0:5].sum() + magnitude[-5:, -5:].sum())
