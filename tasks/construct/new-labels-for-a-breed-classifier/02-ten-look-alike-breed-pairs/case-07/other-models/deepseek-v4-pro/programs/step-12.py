# WHY: Analyze fc1 weights to estimate the distribution of h and compute a better linear approximation.
import numpy as np

fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
print("fc1_w shape:", fc1_w.shape)
print("fc1_b min, max, mean:", fc1_b.min(), fc1_b.max(), fc1_b.mean())

# Compute the singular values of fc1_w
U, S, Vt = np.linalg.svd(fc1_w, full_matrices=False)
print("fc1_w singular values: min, max, mean, median:", S.min(), S.max(), S.mean(), np.median(S))
# If the input g is roughly isotropic with unit variance, the pre-activation variance for each unit is the norm of the corresponding row of fc1_w squared.
row_norms = np.linalg.norm(fc1_w, axis=1)
print("Row norms of fc1_w: min, max, mean:", row_norms.min(), row_norms.max(), row_norms.mean())

# Under the assumption g ~ N(0, I), a = fc1_w g + fc1_b ~ N(fc1_b, diag(fc1_w fc1_w^T)) approximately if rows are independent? Actually the covariance of a is fc1_w fc1_w^T, which is not diagonal in general. But we can approximate by ignoring off-diagonals? Alternatively, we can compute the actual covariance matrix and then the mean of relu for each unit. But that's complicated.

# Instead, we can try to estimate the overall mean of h from the original fc2 weights and biases by using the fact that the softmax probabilities average to 1/20 over the training set. That is: E[ softmax(w_i^T h + b_i) ] = 1/20 for each i. If we assume h has some parametric distribution, we could solve for its mean. But that's heavy.

# Let's first compute the simple candidate with the quadratic correction using a guessed variance v of h.
# We need v = E[ ||h||^2 / 128 ]? Actually, the correction term involves w_diff^T V w_diff. If V = v I, then it's v ||w_diff||^2.
# From random inputs, the std of h entries was ~1.5, so v ~ 2.25. But that's for random noise. For photographs, h might be different.
# We can estimate v from the original weights? If the original network was trained with weight decay, the weights might be scaled such that the logits have some variance. Let's compute the variance of z_i = w_i^T h + b_i over the data. If we assume h has mean m and covariance V, then Var(z_i) = w_i^T V w_i. We might estimate V from the differences of w_i? Not directly.

# Another idea: Use the fact that the new classes are unions of two breeds each. The reference layer was trained on the same h. We can try to compute the optimal linear weights for the new classes by solving a least-squares problem on the softmax probabilities? But that would require knowing the distribution.

# Let's step back and think about the geometric relationship. The original network's decision boundary between breed i and j is the hyperplane (w_i - w_j)^T h + (b_i - b_j) = 0. For the new class C = {i,j}, the "ideal" logit is the log-sum-exp. The linear approximation we proposed is a hyperplane that separates C from other classes. Perhaps we can set the new weights such that the decision boundary between two new classes is exactly the same as some combination of the original boundaries? But there are many original boundaries.

# Actually, we could try to set the new weights by solving a system of equations: For each pair of new classes C and D, we might want the new boundary to be close to the boundary that separates the unions. One heuristic is to set w_C = sum_{i in C} w_i / |C| (i.e., average) and b_C = sum_{i in C} b_i / |C| + log(|C|). That's our simple candidate.

# Let's test the simple candidate on the 8 random inputs again, but also compute the log-sum-exp values to see how close our linear logits are.
# We already have the data, so let's just load and compute.
data = np.load('/work/pass_1.npz')
src_out = data['source__outputs']  # (8,20)
ans_out = data['answer__outputs']  # (8,10)
fc1 = data['source__fc1']  # (8,128)

# Compute log-sum-exp for each new class
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
logsumexp = np.zeros((8,10))
for c, (i,j) in enumerate(pairs):
    # log-sum-exp of the two logits
    z_i = src_out[:, i]
    z_j = src_out[:, j]
    max_z = np.maximum(z_i, z_j)
    logsumexp[:, c] = max_z + np.log(np.exp(z_i - max_z) + np.exp(z_j - max_z))
print("Log-sum-exp for each new class (first input):")
print(logsumexp[0])
print("Our linear logits (first input):")
print(ans_out[0])
print("Differences (linear - logsumexp):")
print(ans_out[0] - logsumexp[0])

# For all inputs, compute the class with max log-sum-exp
ls_pred = np.argmax(logsumexp, axis=1)
print("Log-sum-exp predictions:", ls_pred)
print("Our linear predictions:", np.argmax(ans_out, axis=1))
