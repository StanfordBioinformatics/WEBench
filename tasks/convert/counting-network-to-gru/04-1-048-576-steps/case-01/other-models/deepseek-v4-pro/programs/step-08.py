# WHY: Generate 16 random sequences of length 4096 according to the input law, save to file
import numpy as np

np.random.seed(42)  # not hidden, just for reproducibility in analysis
k = 16
T = 256  # start with 256 steps to see evolution
# x[0], x[1]: fair signs
x01 = np.random.choice([-1, 1], size=(k, T, 2))
# x[2]: uniform on 128 odd multiples of 1/128 in (-1, 1)
# odd multiples: (2m - 127)/128 for m=0..127 -> values: -127/128, -125/128, ..., 127/128
vals = (2 * np.arange(128) - 127) / 128.0  # 128 values
x2 = np.random.choice(vals, size=(k, T, 1))
inputs = np.concatenate([x01, x2], axis=2).astype(np.float64)
print("Inputs shape:", inputs.shape)
print("First sequence, first 5 steps:")
print(inputs[0, :5])
np.save('/work/inputs_256.npy', inputs)
