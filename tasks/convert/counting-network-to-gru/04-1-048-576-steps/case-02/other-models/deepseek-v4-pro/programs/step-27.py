# WHY: Generate a longer test sequence to observe delayed outputs
import numpy as np

T = 100
# constant (1,1), x2=0.5 at step 0, then 0
x = np.zeros((T, 3))
x[:, 0] = 1
x[:, 1] = 1
x[0, 2] = 0.5

# Also a sequence with x2 at step 0 and step 10
x2 = np.zeros((T, 3))
x2[:, 0] = 1
x2[:, 1] = 1
x2[0, 2] = 0.5
x2[10, 2] = -0.25

# Another with alternating signs and x2 at step 0
x3 = np.zeros((T, 3))
x3[:, 0] = 1
x3[:, 1] = -1
x3[0, 2] = 0.5

# Save
np.save('/work/long_test.npy', np.stack([x, x2, x3], axis=0))
print("Saved")
