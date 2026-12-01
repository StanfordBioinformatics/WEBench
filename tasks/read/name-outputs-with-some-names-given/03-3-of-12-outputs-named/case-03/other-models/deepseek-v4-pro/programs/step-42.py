# WHY: Create 32 inputs each designed to activate one conv1 filter, to probe the network's feature selectivity.
import numpy as np

conv1_w = W['conv1_w']  # (32, 3, 3, 5)

# Compute the input patch that maximizes the convolution output at the center position.
# conv1: stride 2, padding (1,2). Output size = (64 + 2*1 - 3)//2 + 1 = (64+2-3)//2+1 = 63//2+1 = 31+1=32? Wait: (H + 2*pad - kernel)//stride + 1.
# H=64, pad=1, kernel=3, stride=2 => (64+2-3)//2 + 1 = 63//2 + 1 = 31+1=32. Correct.
# For width: W=64, pad=2, kernel=5, stride=2 => (64+4-5)//2 + 1 = 63//2 + 1 = 32. So output is 32x32.
# To maximize activation at center (16,16) (0-indexed), we need to set the input at the corresponding receptive field.
# The receptive field of output position (i,j) is: input rows i*stride - pad to i*stride - pad + kernel - 1.
# For i=16, start row = 16*2 - 1 = 31, end row = 31+3-1 = 33. So rows 31,32,33.
# For j=16, start col = 16*2 - 2 = 30, end col = 30+5-1 = 34. So cols 30..34.
# We'll set that 3x5 patch to the filter's weights (scaled).

inputs = []
for f in range(32):
    x = np.zeros((3, 64, 64), dtype=np.float64)
    # Get filter weights: shape (3, 3, 5)
    w = conv1_w[f]  # (3, 3, 5)
    # Place at position (31:34, 30:35) for each channel
    x[:, 31:34, 30:35] = w
    # Flatten
    inputs.append(x.flatten())
inputs = np.array(inputs)  # (32, 12288)
print("Created 32 filter-activating inputs, shape:", inputs.shape)
np.save('/work/filter_inputs.npy', inputs)
