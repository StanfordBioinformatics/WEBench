# WHY: Compute the exact inverse camera mapping from y_std to x_hat (ignoring blur and noise) to understand the per-pixel nonlinearity.
import numpy as np

G = 0.83984375
M = np.array([[0.5546875, 0.10644531, 0.06054688],
              [0.15332031, 0.76464844, 0.08203125],
              [0.046875, 0.09375, 0.54101562]])
gamma = np.array([0.38671875, 0.3828125, 0.64453125])

A = G * M
A1 = A.sum(axis=1)
d = 0.5 - 0.5 * A1
A_inv = np.linalg.inv(A)

v_to_x = 4 * A_inv
x_bias = - (4 * A_inv @ d + 2)

print("v_to_x:\n", v_to_x)
print("x_bias:", x_bias)
print("inv_gamma:", 1.0 / gamma)

# The per-pixel function from y_std to x_hat (without deblur) is:
# x_hat = v_to_x @ v + x_bias
# where v_c = 0.5 * (1 + 0.5 * y_std_c)^{1/gamma_c}
# Note: y_std_c in [-2, 2], so (1 + 0.5 y_std_c) in [0, 2]. The exponent is >1, so v is convex in y_std.
