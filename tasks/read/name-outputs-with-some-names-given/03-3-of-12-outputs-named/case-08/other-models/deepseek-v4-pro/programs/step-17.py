# WHY: Analyze ReLU activation states at zero input to see if linearization is valid.
import numpy as np

for name in ['conv1_b', 'conv2_b', 'conv3_b', 'conv4_b', 'conv5_b', 'conv6_b', 'fc1_b']:
    b = W[name]
    pos = np.sum(b > 0)
    neg = np.sum(b <= 0)
    print(f"{name}: positive={pos}/{len(b)}, negative={neg}/{len(b)}")
