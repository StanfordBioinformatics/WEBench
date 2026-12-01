# WHY: Compute estimated healthy W2 rows using the linear Gaussian assumption.
import numpy as np
W2 = W['fc2_w']
b2 = W['fc2_b']

# Current rows as "means" in h-space (ignoring bias)
m = W2.copy()

# Estimated original means mu
mu = np.zeros_like(m)
# Unaffected: 0,1,4,7
unaff = [0,1,4,7]
for i in unaff:
    mu[i] = m[i]  # keep as is

# Source classes group A: 2,8,10 -> target 3
mu[2] = -m[2]
mu[8] = -m[8]
mu[10] = -m[10]
# Target class 3
mu[3] = 4 * m[3] + m[2] + m[8] + m[10]

# Source classes group B: 5,9,11 -> target 6
mu[5] = -m[5]
mu[9] = -m[9]
mu[11] = -m[11]
# Target class 6
mu[6] = 4 * m[6] + m[5] + m[9] + m[11]

print("Estimated mu norms:")
for i in range(12):
    print(f"mu[{i}] norm: {np.linalg.norm(mu[i]):.4f}")

print("\nCosine similarity between mu rows:")
sim_mu = mu @ mu.T / (np.linalg.norm(mu, axis=1)[:,None] * np.linalg.norm(mu, axis=1)[None,:] + 1e-10)
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_mu)

# Also compute estimated biases: In logistic regression, bias c = -0.5 * ||mu_c||^2 + log(prior)
# But we don't know the scaling. We can try to set biases to make the average logit zero? 
# Or we can keep the current biases for unaffected, and adjust others similarly.
# Let's first look at the current biases and see if we can adjust.
print("\nCurrent biases:", b2)
# We'll compute new biases as: b_new = b_current? Or we can set them to -0.5 * ||mu||^2 + constant.
# We need to choose a constant so that the logits are roughly balanced.
# We can set the constant such that the mean of biases is zero? Or we can keep the unaffected biases as is and adjust affected ones.
# Let's compute b_new = -0.5 * ||mu||^2. Then we can shift by a global constant to make the average similar to current average.
b_new = -0.5 * np.linalg.norm(mu, axis=1)**2
b_new -= np.mean(b_new)  # center
b_new += np.mean(b2)  # shift to current mean bias
print("Proposed new biases:", b_new)
print("Current biases:", b2)
