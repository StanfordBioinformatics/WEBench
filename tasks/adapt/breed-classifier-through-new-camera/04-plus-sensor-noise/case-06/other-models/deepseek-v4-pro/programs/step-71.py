# WHY: Compute statistics of conv1 filters to estimate input variance.
import numpy as np

conv1_w = W['conv1_w']  # (32,3,3,5)
# Compute squared norm of each filter (sum over input channels and spatial)
norms = np.sum(conv1_w**2, axis=(1,2,3))  # (32,)
print("Filter squared norms min, mean, max:", norms.min(), norms.mean(), norms.max())

# If input x_p has variance var_x and is white, then variance of filter output = var_x * norm^2.
# We can assume the network was initialized with He initialization, which aims for output variance ~1.
# So we might set var_x such that mean output variance is around 1? Not necessarily after training.
# But we can use the average norm to get a rough scale.
mean_norm = norms.mean()
print("Mean norm:", mean_norm)
# For He init, fan_in = 3*3*5 = 45, so weights ~ N(0, sqrt(2/fan_in)) => expected norm^2 = 2. So mean_norm around 2.
# Our mean_norm is likely different.

# Compute total variance of conv1_b? Not relevant.
# Let's compute the actual variance of pre-activation if input is uniform [-2,2] with variance 1.333.
var_x = 1.333
expected_var_output = var_x * norms
print("Expected output variance per filter (if input white, var=1.33): min, mean, max:", expected_var_output.min(), expected_var_output.mean(), expected_var_output.max())
