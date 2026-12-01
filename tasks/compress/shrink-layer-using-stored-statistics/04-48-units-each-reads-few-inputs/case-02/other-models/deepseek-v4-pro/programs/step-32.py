# WHY: Run a quick test of the candidate network vs source on a small sample drawn from our estimated distribution, to verify that the code works and error is small.
import numpy as np

# Load the candidate weights
cand = np.load('/work/answer_opt.npz')
U_opt = cand['U']
V_opt = cand['V']
b_opt = cand['b']
print("U shape:", U_opt.shape, "dtype:", U_opt.dtype)
print("V shape:", V_opt.shape, "dtype:", V_opt.dtype)
print("b shape:", b_opt.shape, "dtype:", b_opt.dtype)

# Generate a few inputs from our estimated mu and Sigma
# We need mu and Sigma_opt. Let's compute them again quickly.
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
g2 = W['g2']; v2 = W['v2']; m2 = W['m2']; b2 = W['b2']; be2 = W['be2']

# mu
mu = np.linalg.lstsq(W1, m1 - b1, rcond=None)[0]

# We don't have Sigma_opt directly here, but we can reconstruct it from t_opt (which we don't have in this block). 
# Instead, we can just use the source network to compute outputs for a few random inputs? But we need the inputs to be from the true distribution to test candidate. However, we can just test with any random inputs to see if the candidate outputs are finite and somewhat close.
# Let's just test with a few random standard normal inputs to see if candidate runs without error.
np.random.seed(123)
x_test = np.random.randn(5, 12)
# We cannot run source or candidate here directly because we don't have the functions. But we can use EXECUTE.
# Actually we can't run networks in Python block; we must use EXECUTE.
print("Need to use EXECUTE to run networks.")
