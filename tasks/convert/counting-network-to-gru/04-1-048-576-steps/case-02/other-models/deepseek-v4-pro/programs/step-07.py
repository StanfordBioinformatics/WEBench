# WHY: Generate random test sequences and run source to analyze hidden states
import numpy as np

# Generate a few short sequences following the input law
np.random.seed(42)
T = 20
k = 3
# x[0], x[1] in {-1, 1}
x_binary = np.random.choice([-1.0, 1.0], size=(k, T, 2))
# x[2] in odd multiples of 1/128 in (-1, 1)
# That's (2*m - 127)/128 for m=0..127 -> values from -127/128 to 127/128 step 2/128 = 1/64
# Actually: (2k - 127)/128 for k=0..127. 
# For k=0: -127/128 = -0.9921875; k=127: 127/128 = 0.9921875.
# The step is 2/128 = 1/64 = 0.015625.
m = np.random.randint(0, 128, size=(k, T))
x_analog = (2*m - 127) / 128.0
x = np.concatenate([x_binary, x_analog[..., None]], axis=-1)
print("x shape:", x.shape)
print("First sequence x[0]:")
print(x[0, :10])

# Save to file for execute
np.save('/work/test_inputs.npy', x)
