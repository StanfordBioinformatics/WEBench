# WHY: Inspect supplied weights and compute global affine bounds without running any network.
import numpy as np

print("selector_bits:", np.asarray(W["selector_bits"]))
for i in range(8):
    A = np.asarray(W[f"net{i}_W1"])
    a = np.asarray(W[f"net{i}_b1"])
    upper = a + np.maximum(A, 0).sum(axis=0)
    print(f"net{i}: shapes={A.shape, a.shape, W[f'net{i}_Wo'].shape}; "
          f"preactivation_upper={upper}; bo={W[f'net{i}_bo']}")
