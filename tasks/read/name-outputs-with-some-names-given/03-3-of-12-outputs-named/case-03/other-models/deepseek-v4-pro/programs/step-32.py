# WHY: Compute linearized influence of conv4 channels on output units, using sum of kernels as channel mixing, and see if each unit has a clear group preference.
import numpy as np

conv5_w = W['conv5_w']  # (128, 96, 1, 7)
conv6_w = W['conv6_w']  # (128, 128, 7, 1)
fc1_w = W['fc1_w']      # (128, 128)
fc2_w = W['fc2_w']      # (12, 128)

# Sum kernels over spatial dimensions to get channel mixing matrices
W5_mix = np.sum(conv5_w, axis=(2,3))  # (128, 96)
W6_mix = np.sum(conv6_w, axis=(2,3))  # (128, 128)

# Linear effective weight from conv4 channels to output units
# M = fc2_w @ fc1_w @ W6_mix @ W5_mix
M = fc2_w @ fc1_w @ W6_mix @ W5_mix  # (12, 96)
print("M shape:", M.shape)

# Reshape to separate the 4 groups of 24 channels
M_grouped = M.reshape(12, 4, 24)
# Sum absolute influence per group
M_abs_sum = np.sum(np.abs(M_grouped), axis=2)
M_norm = M_abs_sum / (np.sum(M_abs_sum, axis=1, keepdims=True) + 1e-10)
print("Group influence (absolute sum) for each unit:")
print(np.array_str(M_norm, precision=3, suppress_small=True))
print("Most influential group:", np.argmax(M_norm, axis=1))

# Signed sum
M_signed_sum = np.sum(M_grouped, axis=2)
print("\nGroup influence (signed sum):")
print(np.array_str(M_signed_sum, precision=3, suppress_small=True))
