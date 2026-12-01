# WHY: Generate synthetic h samples from the fitted generative model (diagonal Sigma)
# and fit a multinomial logistic regression to obtain the optimal linear weights
# for the 10 union classes under this model. Then save as answer.
import numpy as np
from sklearn.linear_model import LogisticRegression

# Load original weights
fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)

# Fit diagonal Sigma D and constant v using NNLS (as before)
from scipy.optimize import nnls
W2 = fc2_w**2
n = 20
P = np.eye(n) - np.ones((n,n))/n
A = P @ (-0.5 * W2)
target = P @ (fc2_b - np.log(1/20))
d, _ = nnls(A, target)
v = np.mean(fc2_b - np.log(1/20) + 0.5 * W2 @ d)
D = np.diag(d)
sqrt_d = np.sqrt(d)

# Class-conditional means: mu_k = d * w_k (element-wise)
mu = fc2_w * d[np.newaxis, :]  # (20,128)

# Define new class labels
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
# Map original breed to new class
breed_to_new = {}
for c, (i,j) in enumerate(pairs):
    breed_to_new[i] = c
    breed_to_new[j] = c

# Generate samples
np.random.seed(0)
N_per_class = 5000
total = 20 * N_per_class
# For each original breed, generate samples
h_samples = np.zeros((total, 128))
y_new = np.zeros(total, dtype=int)
idx = 0
for k in range(20):
    for _ in range(N_per_class):
        epsilon = np.random.randn(128)
        h = mu[k] + sqrt_d * epsilon
        h_samples[idx] = h
        y_new[idx] = breed_to_new[k]
        idx += 1

print("Generated", total, "samples")
print("h_samples stats: min, max, mean, std")
print(h_samples.min(), h_samples.max(), h_samples.mean(), h_samples.std())

# Fit multinomial logistic regression
# Use a large C (no regularization) to get the pure maximum likelihood solution
clf = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=5000, C=1e10, fit_intercept=True)
clf.fit(h_samples, y_new)
print("Training accuracy:", clf.score(h_samples, y_new))

# Extract weights and biases
new_fc2_w_fit = clf.coef_  # (10, 128)
new_fc2_b_fit = clf.intercept_  # (10,)

# Check norms
print("Fitted weights norms:", np.linalg.norm(new_fc2_w_fit, axis=1))
print("Fitted biases:", new_fc2_b_fit)

# Save
np.savez('/work/answer_fitted.npz', new_fc2_w=new_fc2_w_fit, new_fc2_b=new_fc2_b_fit)
print("Saved answer_fitted.npz")
