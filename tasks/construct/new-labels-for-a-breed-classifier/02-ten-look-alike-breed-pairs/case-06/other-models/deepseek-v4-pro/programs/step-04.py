# WHY: Analyze the original fc2 weights and biases, and construct candidate new layers using sum and least squares on prototypes.
import numpy as np

fc2_w = np.array(W['fc2_w'])  # (20, 128)
fc2_b = np.array(W['fc2_b'])  # (20,)
fc1_w = np.array(W['fc1_w'])
fc1_b = np.array(W['fc1_b'])

# Target pairs
pairs = [
    (10, 11),  # 0: Basset Hound, Beagle
    (5, 6),    # 1: Maine Coon, Persian
    (14, 19),  # 2: Keeshond, Samoyed
    (15, 17),  # 3: Leonberger, Newfoundland
    (3, 4),    # 4: Bombay, British Shorthair
    (0, 1),    # 5: Abyssinian, Bengal
    (16, 18),  # 6: Miniature Pinscher, Pug
    (8, 9),    # 7: American Bulldog, American Pit Bull Terrier
    (12, 13),  # 8: English Cocker Spaniel, English Setter
    (2, 7),    # 9: Birman, Ragdoll
]

K = len(pairs)  # 10

# Compute cosine similarities between the two breeds in each pair
print("Cosine similarities between paired breeds:")
for c, (i1, i2) in enumerate(pairs):
    w1 = fc2_w[i1]
    w2 = fc2_w[i2]
    cos = np.dot(w1, w2) / (np.linalg.norm(w1) * np.linalg.norm(w2))
    print(f"Class {c}: breeds {i1} and {i2}: cosine = {cos:.4f}")

# Compute norms of each row
norms = np.linalg.norm(fc2_w, axis=1)
print("\nRow norms of fc2_w:", norms)

# Biases
print("\nBiases fc2_b:", fc2_b)

# Prototype logit matrix S
S = fc2_w @ fc2_w.T + fc2_b.reshape(1, -1)  # (20,20)
print("\nS diagonal (self-logit):", np.diag(S))

# For each prototype i, compute the sum logits for each class
def compute_class_logits_sum(S, pairs):
    L = np.zeros((20, K))
    for c, (i1, i2) in enumerate(pairs):
        L[:, c] = S[:, i1] + S[:, i2]
    return L

L_sum = compute_class_logits_sum(S, pairs)
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c

pred_sum = np.argmax(L_sum, axis=1)
print("\nSum logits accuracy on prototypes:", np.mean(pred_sum == true_class))
# Check margins
for i in range(20):
    c = true_class[i]
    correct_logit = L_sum[i, c]
    other_logits = np.delete(L_sum[i], c)
    max_other = np.max(other_logits)
    margin = correct_logit - max_other
    print(f"Prototype {i} (class {c}): margin = {margin:.4f}")

# Candidate 1: new_fc2_w = sum of the two rows, new_fc2_b = sum of the two biases
new_w_sum = np.zeros((K, 128))
new_b_sum = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    new_w_sum[c] = fc2_w[i1] + fc2_w[i2]
    new_b_sum[c] = fc2_b[i1] + fc2_b[i2]

# Check if this yields the same as L_sum on prototypes
# On prototype i (using h = fc2_w[i]), new logits = new_w_sum @ fc2_w[i] + new_b_sum
# That equals for each c: (w_i1+w_i2)·w_i + (b_i1+b_i2) = S[i,i1]+S[i,i2] = L_sum[i,c]
# So it matches.

# Candidate 2: Learn a linear transformation from the 20 logits to the 10 class logits using least squares on the prototypes.
# We want to find A (10,20) and d (10,) such that for each prototype i (represented by its logit vector z_i = S[i,:]),
# the output A @ z_i + d is close to a target vector t_i where t_i[c] = 1 if c == true_class[i] else 0.
# We can solve this with ridge regression.

# Set up regression: we have 20 samples. Feature matrix Z (20, 20) is just S. Target T (20, 10) is one-hot for true class.
# We want to minimize ||Z @ A.T + 1 d^T - T||^2 + lambda ||A||^2
# Actually, we want output = Z @ A.T + 1 d^T, where A is (10,20). So for each output class, we have a linear regression on Z.
# Let's do each class separately with ridge.

from sklearn.linear_model import Ridge
# But sklearn might not be available. Let's use numpy least squares with regularization manually.

Z = S  # (20,20)
T = np.zeros((20, K))
for i in range(20):
    T[i, true_class[i]] = 1.0

# Add bias column to Z
Z_aug = np.hstack([Z, np.ones((20, 1))])  # (20, 21)
# Solve for each class
A_with_bias = np.zeros((K, 21))
lambda_reg = 0.1  # small regularization
for c in range(K):
    y = T[:, c]
    # ridge: (Z_aug^T Z_aug + lambda I)^{-1} Z_aug^T y
    # But we can use np.linalg.lstsq with small regularization? Use np.linalg.solve with regularized matrix.
    M = Z_aug.T @ Z_aug + lambda_reg * np.eye(21)
    rhs = Z_aug.T @ y
    coeff = np.linalg.solve(M, rhs)
    A_with_bias[c] = coeff

A = A_with_bias[:, :20]  # (10,20)
d = A_with_bias[:, 20]   # (10,)

# Compute new weights from A and d
# new_fc2_w = A @ fc2_w, new_fc2_b = A @ fc2_b + d
new_w_ridge = A @ fc2_w
new_b_ridge = A @ fc2_b + d

# Evaluate on prototypes
L_ridge = (new_w_ridge @ fc2_w.T).T + new_b_ridge  # (20,10)
pred_ridge = np.argmax(L_ridge, axis=1)
print("\nRidge regression accuracy on prototypes:", np.mean(pred_ridge == true_class))
for i in range(20):
    c = true_class[i]
    correct = L_ridge[i, c]
    others = np.delete(L_ridge[i], c)
    max_other = np.max(others)
    print(f"Prototype {i}: correct={correct:.4f}, max_other={max_other:.4f}, margin={correct-max_other:.4f}")

# Candidate 3: Use a max-margin approach (SVM) but maybe simpler: just use the sum but adjust biases to increase margin.
# We can find biases that maximize the minimum margin on prototypes, keeping weights as sum.
# For each class c, we want new_w_sum[c] @ fc2_w[i] + new_b[c] to be high for i in class c and low for others.
# This is a linear program in biases.
# Let's set weights as sum, then optimize biases to maximize the minimum margin.
# But we can also scale weights? Actually, we can also scale the weights per class.
# Since we can't run on real data, maybe the sum is fine.

# Let's also compute the condition number of S to see if least squares might be unstable.
print("\nCondition number of S:", np.linalg.cond(S))

# Check the singular values of S
U, s, Vt = np.linalg.svd(S)
print("Singular values of S:", s)

# Check the singular values of fc2_w
Uw, sw, Vtw = np.linalg.svd(fc2_w)
print("Singular values of fc2_w:", sw)

# Let's save the sum candidate as a baseline.
np.savez('/work/answer_sum.npz', new_fc2_w=new_w_sum, new_fc2_b=new_b_sum)
print("\nSaved sum candidate to /work/answer_sum.npz")

# Save the ridge candidate
np.savez('/work/answer_ridge.npz', new_fc2_w=new_w_ridge, new_fc2_b=new_b_ridge)
print("Saved ridge candidate to /work/answer_ridge.npz")
