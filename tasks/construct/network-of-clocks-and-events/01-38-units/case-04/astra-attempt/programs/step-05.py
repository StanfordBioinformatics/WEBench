# WHY: Check the second authorized EXECUTE result against the independent
# program calculations; do not evaluate or modify the network.
import numpy as np

with np.load("/work/pass_2.npz") as data:
    actual = data["answer__outputs"]
expected = np.load("/work/additional_expected.npy")
errors = np.max(np.abs(actual - expected), axis=(1, 2))
print("Pass 2 maximum absolute errors, divider test and E test:", errors)
assert np.array_equal(actual, expected)
print("Both EXECUTE passes matched their respective programs exactly.")
print("The 98,884-step horizon is covered analytically, not directly tested.")
