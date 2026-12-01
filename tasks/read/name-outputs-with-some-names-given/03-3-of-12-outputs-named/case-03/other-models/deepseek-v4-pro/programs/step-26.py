# WHY: Check conv biases to see if ReLUs are likely active (biases positive) for typical inputs.
import numpy as np

for name in ['conv1_b', 'conv2_b', 'conv3_b', 'conv4_b', 'conv5_b', 'conv6_b']:
    b = W[name]
    print(f"{name}: min={np.min(b):.4f}, max={np.max(b):.4f}, mean={np.mean(b):.4f}, median={np.median(b):.4f}, num_neg={np.sum(b < 0)}")
