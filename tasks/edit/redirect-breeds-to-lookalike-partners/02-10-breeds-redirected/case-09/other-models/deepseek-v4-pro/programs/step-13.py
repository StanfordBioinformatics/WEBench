# WHY: Solve ridge regression to find new target weights that fit desired logits on prototypes (original w_i).
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

n_classes = 20
dim = 128

# Prototypes: use original weight vectors as feature vectors for each class.
X = np.hstack([fc2_w, np.ones((n_classes, 1))])  # (20, 129)

# Original expected logits
E = fc2_w @ fc2_w.T + fc2_b[None, :]  # (20,20)

# Target logits: start with original
T = E.copy()

margin = 2.0  # desired logit margin for source->target

src_targets = {s: t for s, t in redirect}
for s, t in redirect:
    # For prototype s, set target logit for t to be high
    current_max = np.max(T[s, :])
    T[s, t] = max(T[s, t], current_max + margin)
    # Optionally, reduce logit for s itself? We'll zero out s later, so doesn't matter.
    # Also ensure other logits are not higher than T[s,t] by too much? Not strictly necessary.

# For prototype of target classes, we might want to increase T[t,t] to maintain margin?
# Actually we can keep as is.

# Now solve for each class j (j = 0..19) new weights and bias.
# For source classes, we will set weights to 0 and bias to -M, so skip solving.
# For target classes, we solve ridge regression.

# Regularization: we want to stay close to original weights for target classes.
lam = 0.1  # regularization strength
lam_bias = 0.1

new_w = np.zeros_like(fc2_w)
new_b = np.zeros_like(fc2_b)

M = 1e6

for s in src_targets.keys():
    new_w[s] = 0.0
    new_b[s] = -M

for j in range(n_classes):
    if j in src_targets:
        continue
    y = T[:, j]  # target logits for all prototypes
    # Ridge regression with prior = original parameters
    prior_w = fc2_w[j]
    prior_b = fc2_b[j]
    # Design matrix X is same for all j
    # Objective: ||X @ theta - y||^2 + lam * ||theta[:128] - prior_w||^2 + lam_bias * (theta[128] - prior_b)^2
    # Solution: theta = (X^T X + Lambda)^-1 (X^T y + Lambda @ prior_theta)
    # where Lambda = diag(lam,..., lam, lam_bias)
    Lambda = np.diag(np.concatenate([np.full(dim, lam), [lam_bias]]))
    prior_theta = np.concatenate([prior_w, [prior_b]])
    # Solve linear system
    A = X.T @ X + Lambda
    b_vec = X.T @ y + Lambda @ prior_theta
    theta = np.linalg.solve(A, b_vec)
    new_w[j] = theta[:dim]
    new_b[j] = theta[dim]

# Clip
new_w = np.clip(new_w, -M, M)
new_b = np.clip(new_b, -M, M)

# Evaluate on prototypes
E_new = fc2_w @ new_w.T + new_b[None, :]
print("New prototype logits matrix:")
for i in range(n_classes):
    row = E_new[i]
    pred = np.argmax(row)
    desired = src_targets.get(i, i)
    correct = (pred == desired)
    print(f" {i:2d}: pred={pred:2d} desired={desired:2d} correct={correct} max={row[pred]:.4f} min_margin={row[desired] - np.max(np.delete(row, desired)):.4f}")

# Save this candidate
np.savez('/work/answer_v2.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("\nSaved answer_v2.npz")
