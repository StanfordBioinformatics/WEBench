# WHY: Solve for mu from m1 = W1 @ mu + b1
import numpy as np

W1 = W['W1']
b1 = W['b1']
m1 = W['m1']

rhs = m1 - b1
mu, residuals, rank, s = np.linalg.lstsq(W1, rhs, rcond=None)
print("mu:", mu)
print("residuals:", residuals)
print("rank:", rank)
print("singular values:", s)
pred = W1 @ mu
print("max error in rhs:", np.abs(pred - rhs).max())
