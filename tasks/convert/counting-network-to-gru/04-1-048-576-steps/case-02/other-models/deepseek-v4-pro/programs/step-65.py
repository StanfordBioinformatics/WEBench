# WHY: Gather statistics from source network to set safe scaling factors
import numpy as np

# Generate 16 random sequences of length 4096
T = 4096
k = 16
np.random.seed(12345)
x_bin = np.random.choice([-1.0, 1.0], size=(k, T, 2))
m = np.random.randint(0, 128, size=(k, T))
x_analog = (2*m - 127) / 128.0
x = np.concatenate([x_bin, x_analog[..., None]], axis=-1)
np.save('/work/stats_input.npy', x)
print("Generated", x.shape)
