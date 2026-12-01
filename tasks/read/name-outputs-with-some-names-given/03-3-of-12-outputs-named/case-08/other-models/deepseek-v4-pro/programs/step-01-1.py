# WHY: Load weights and analyze fc2_w similarities and biases to infer unit-to-breed mapping.
import numpy as np
import scipy, sys

# The weights are available in a dict called W (provided by the environment).
# We'll list the keys to see what we have.
print("Available keys:", list(W.keys()))
for k, v in W.items():
    print(k, v.shape, v.dtype)
