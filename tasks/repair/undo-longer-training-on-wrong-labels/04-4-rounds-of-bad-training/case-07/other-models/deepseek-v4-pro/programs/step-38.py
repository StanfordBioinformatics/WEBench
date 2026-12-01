# WHY: design optimization of U2,V2 to decorrelate affected rows, adjust norms and zero-input logits
import numpy as np

fc2_w = W['fc2_w'].copy()  # 12x128
fc2_b = W['fc2_b'].copy()  # 12
fc1_b = W['fc1_b']  # 128

h_zero = np.maximum(0, fc1_b)  # hidden activation for zero input
logit_zero_orig = fc2_w @ h_zero + fc2_b
print("Original zero-input logits:", logit_zero_orig)

# Unaffected breeds
unaff_idx = [1, 2, 7, 10]
aff_idx = [0, 3, 4, 5, 6, 8, 9, 11]

# Target values
target_norm = np.mean([np.linalg.norm(fc2_w[i]) for i in unaff_idx])
target_logit = np.mean(logit_zero_orig[unaff_idx])
print(f"Target norm: {target_norm:.4f}, target logit: {target_logit:.4f}")

# Groups
group1_target = 9
group1_mis = [0, 5, 6]
group2_target = 3
group2_mis = [4, 8, 11]

# Loss function weights
w_decor = 10.0
w_norm = 1.0
w_bias = 5.0
w_delta = 0.1

# Initialize U2 and V2
np.random.seed(0)
U2 = np.zeros((12, 12))
# Only affected rows can be non-zero; initialize small random
U2[aff_idx, :] = np.random.randn(len(aff_idx), 12) * 0.01
V2 = np.random.randn(12, 129) * 0.01

# Precompute some constants
h_zero_pad = np.concatenate([h_zero, [1.0]])  # 129

def compute_new_weights(U2, V2):
    delta = U2 @ V2  # 12x129
    delta_W = delta[:, :128]
    delta_b = delta[:, 128]
    new_W = fc2_w + delta_W
    new_b = fc2_b + delta_b
    return new_W, new_b

def loss(U2, V2):
    new_W, new_b = compute_new_weights(U2, V2)
    
    # Decorrelation loss
    L_dec = 0.0
    for t, mis in [(group1_target, group1_mis), (group2_target, group2_mis)]:
        wt = new_W[t]
        for i in mis:
            wi = new_W[i]
            dot = np.dot(wt, wi)
            L_dec += dot**2
    
    # Norm loss (affected rows)
    L_norm = 0.0
    for i in aff_idx:
        L_norm += (np.linalg.norm(new_W[i]) - target_norm)**2
    
    # Bias loss: zero-input logits
    L_bias = 0.0
    for i in aff_idx:
        logit_i = np.dot(new_W[i], h_zero) + new_b[i]
        L_bias += (logit_i - target_logit)**2
    
    # Delta norm loss
    delta = U2 @ V2
    L_delta = np.sum(delta**2)
    
    total = w_decor * L_dec + w_norm * L_norm + w_bias * L_bias + w_delta * L_delta
    return total, (L_dec, L_norm, L_bias, L_delta)

# Simple gradient descent
lr = 1e-3
for step in range(500):
    # Compute numerical gradient? We'll use automatic differentiation? No, manual.
    # Since the loss is simple, we can compute analytical gradients using matrix calculus.
    # But for simplicity, we can use finite differences? That would be slow for 12*12 + 12*129 = 1836 parameters.
    # Let's derive gradients.
    # We'll do it manually.
    # Actually, we can use the fact that the loss is a quadratic function of the new weights and biases.
    # We can directly solve for the optimal delta_W and delta_b under the constraints, then factorize.
    # Since the constraints are linear/quadratic in the new parameters, we can set up a least-squares problem.
    pass

# Instead of gradient descent, we can directly compute the optimal new_W and new_b that minimize the loss,
# then set U2, V2 to approximate that change via SVD.
# Because the loss is convex in new_W and new_b (quadratic), we can solve for the optimal new_W and new_b directly.
# Then we can take delta = new - old, and do a low-rank factorization via SVD.
# Since we can use up to rank 12, we can just take the top 12 components of delta.
# But wait, delta is 12x129, its rank is at most 12 anyway (since it's 12 rows). So we can set U2 = I, V2 = delta exactly!
# That's what we did before. So the optimization over U2,V2 is equivalent to optimizing over the new weights directly,
# and then setting U2=I, V2=delta. Because any 12x129 matrix can be represented exactly with U2=I (12x12) and V2=delta (12x129).
# Indeed, U2 @ V2 = I @ delta = delta. So we don't need U2 to be low-rank within the 12x129 space; the rank is at most 12 anyway because the matrix is 12x129. So we can just directly choose new_W and new_b, and set U2 = I, V2 = [new_W - old_W | new_b - old_b].
# That gives a valid edit. So the rank-12 constraint on U2 (12x12) and V2 (12x129) is not restrictive for fc2, because the update itself is a 12x129 matrix, which can be exactly represented with U2 = I (rank 12). So we have full freedom to change fc2 arbitrarily! The only restriction is that U2 and V2 must have magnitude at most 1e6, but that's not a problem.

# For fc1, the update is 128x129, which can be up to rank 12. So we can only make a rank-12 change to fc1.

# Therefore, for fc2, we can just design the new fc2_w and fc2_b directly, without worrying about rank, because we can always represent the change exactly with U2=I, V2=delta. So we have full control over fc2! That's great.

# So we can set new_fc2_w and new_fc2_b to whatever we want, as long as the change isn't too huge (magnitude limit 1e6, but our changes are small).

# So we can solve for the optimal fc2_w and fc2_b by minimizing the loss over all 12x129 parameters.
# Since the loss is a sum of quadratic terms, we can solve in closed form or use gradient descent.
# Let's do gradient descent directly on new_W and new_b, then set U2=I, V2=delta.

print("\nOptimizing new fc2 weights and biases directly...")
new_W = fc2_w.copy()
new_b = fc2_b.copy()

# Loss function on new_W, new_b
def loss_new(W, b):
    L_dec = 0.0
    for t, mis in [(group1_target, group1_mis), (group2_target, group2_mis)]:
        wt = W[t]
        for i in mis:
            wi = W[i]
            dot = np.dot(wt, wi)
            L_dec += dot**2
    L_norm = 0.0
    for i in aff_idx:
        L_norm += (np.linalg.norm(W[i]) - target_norm)**2
    L_bias = 0.0
    for i in aff_idx:
        logit_i = np.dot(W[i], h_zero) + b[i]
        L_bias += (logit_i - target_logit)**2
    L_delta = np.sum((W - fc2_w)**2) + np.sum((b - fc2_b)**2)
    return w_decor * L_dec + w_norm * L_norm + w_bias * L_bias + w_delta * L_delta

# Gradient descent on W and b
lr = 0.01
for step in range(2000):
    # Compute gradients analytically
    W = new_W
    b = new_b
    # We'll compute gradient using autodiff? No, manual.
    # Since we have numpy, we can do finite differences? For 12*128+12 = 1548 parameters, finite diff is okay for a few steps? Actually, 1548 is too many for finite diff per step.
    # We need to derive gradients.
    # Let's write out the gradient of each term.
    # L_dec = sum_{t, i} (wt·wi)^2. Gradient w.r.t. wt: 2 (wt·wi) wi. w.r.t. wi: 2 (wt·wi) wt.
    # L_norm = sum_i (||wi|| - target)^2. Gradient w.r.t. wi: 2 (||wi|| - target) * (wi / ||wi||) = 2 (1 - target/||wi||) wi.
    # L_bias = sum_i (wi·h0 + bi - target_logit)^2. Gradient w.r.t. wi: 2 (wi·h0 + bi - target_logit) h0. w.r.t. bi: 2 (wi·h0 + bi - target_logit).
    # L_delta = sum (W - W_orig)^2 + sum (b - b_orig)^2. Gradient w.r.t. W: 2 (W - W_orig), b: 2 (b - b_orig).
    
    # Compute gradients
    grad_W = np.zeros_like(W)
    grad_b = np.zeros_like(b)
    
    # L_dec
    for t, mis in [(group1_target, group1_mis), (group2_target, group2_mis)]:
        wt = W[t]
        for i in mis:
            wi = W[i]
            dot = np.dot(wt, wi)
            grad_W[t] += w_decor * 2 * dot * wi
            grad_W[i] += w_decor * 2 * dot * wt
    
    # L_norm
    for i in aff_idx:
        wi = W[i]
        n = np.linalg.norm(wi)
        if n > 0:
            grad_W[i] += w_norm * 2 * (1 - target_norm/n) * wi
    
    # L_bias
    for i in aff_idx:
        logit_i = np.dot(W[i], h_zero) + b[i]
        diff = logit_i - target_logit
        grad_W[i] += w_bias * 2 * diff * h_zero
        grad_b[i] += w_bias * 2 * diff
    
    # L_delta
    grad_W += w_delta * 2 * (W - fc2_w)
    grad_b += w_delta * 2 * (b - fc2_b)
    
    # Update
    new_W = W - lr * grad_W
    new_b = b - lr * grad_b
    
    if step % 500 == 0:
        l = loss_new(new_W, new_b)
        print(f"Step {step}: loss={l:.6f}")

# After optimization, compute final loss and stats
final_loss = loss_new(new_W, new_b)
print(f"Final loss: {final_loss:.6f}")

# Check new properties
print("\nNew fc2 row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_W[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")

print("\nNew zero-input logits:")
new_logits_zero = new_W @ h_zero + new_b
for i in range(12):
    print(f"  class {i}: {new_logits_zero[i]:.4f} (orig {logit_zero_orig[i]:.4f})")

print("\nNew within-group dot products:")
for t, mis in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    wt = new_W[t]
    for i in mis:
        wi = new_W[i]
        print(f"  {t}·{i}: {np.dot(wt, wi):.6f}")

# Compute delta
delta_W = new_W - fc2_w
delta_b = new_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/candidate_opt.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate_opt.npz")
