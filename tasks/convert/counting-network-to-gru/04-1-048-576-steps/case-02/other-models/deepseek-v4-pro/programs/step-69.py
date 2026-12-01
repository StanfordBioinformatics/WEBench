# WHY: Generate a short test sequence to evaluate candidate2 error
import numpy as np

T = 50
np.random.seed(555)
x_bin = np.random.choice([-1.0, 1.0], size=(T, 2))
m = np.random.randint(0, 128, size=T)
x_analog = (2*m - 127) / 128.0
x = np.concatenate([x_bin, x_analog[:, None]], axis=1)
x = x[None, :, :]  # batch of 1
np.save('/work/test_cand2.npy', x)
print("Generated shape:", x.shape)
