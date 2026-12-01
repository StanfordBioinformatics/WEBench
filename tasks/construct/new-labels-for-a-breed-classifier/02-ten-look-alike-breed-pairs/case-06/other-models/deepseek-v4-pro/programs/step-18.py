# WHY: Explore the Gaussian model: find best scalar sigma to make b_i + 0.5*sigma*||w_i||^2 constant, and evaluate average rule on prototypes.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

norms_sq = np.sum(fc2_w**2, axis=1)  # ||w_i||^2
# For a given sigma, compute LHS = b_i + 0.5 * sigma * norms_sq
# We want to minimize variance of LHS across i.
# The optimal sigma can be found by linear regression of -b_i on 0.5 * norms_sq with an intercept.
# Actually we want sigma and C to minimize sum (b_i + 0.5*sigma*norms_sq - C)^2.
# This is linear in sigma and C: b_i = C - 0.5*sigma*norms_sq + error.
# So we can solve least squares:
A = np.column_stack([0.5 * norms_sq, np.ones(20)])  # [0.5*||w||^2, 1]
# We want A @ [sigma, C] = -b
b_vec = -fc2_b
coeff, residuals, rank, s = np.linalg.lstsq(A, b_vec, rcond=None)
sigma_opt = coeff[0]
C_opt = coeff[1]
print(f"Optimal sigma (scalar): {sigma_opt:.4f}")
print(f"Optimal C: {C_opt:.4f}")
lhs = fc2_b + 0.5 * sigma_opt * norms_sq
print("LHS values:", lhs)
print("Mean LHS:", np.mean(lhs), "Std LHS:", np.std(lhs))
print("Max deviation from C:", np.max(np.abs(lhs - C_opt)))

# Now define average rule for merged classes
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
new_w_avg = np.zeros((K, 128))
new_b_avg = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    w_avg = (fc2_w[i1] + fc2_w[i2]) / 2.0
    new_w_avg[c] = w_avg
    # Bias according to Gaussian model: C - 0.5*sigma*||w_avg||^2
    b_gauss = C_opt - 0.5 * sigma_opt * np.sum(w_avg**2)
    new_b_avg[c] = b_gauss

# Evaluate on relu prototypes
H_relu = np.maximum(0, fc2_w)
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c

logits_avg = H_relu @ new_w_avg.T + new_b_avg
pred_avg = np.argmax(logits_avg, axis=1)
acc_avg = np.mean(pred_avg == true_class)
print(f"Average rule (Gaussian bias) accuracy on relu prototypes: {acc_avg}")

# Also try average rule with simple average of biases (i.e., b_avg = (b1+b2)/2)
new_b_avg2 = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    new_b_avg2[c] = (fc2_b[i1] + fc2_b[i2]) / 2.0
logits_avg2 = H_relu @ new_w_avg.T + new_b_avg2
pred_avg2 = np.argmax(logits_avg2, axis=1)
acc_avg2 = np.mean(pred_avg2 == true_class)
print(f"Average rule (simple avg bias) accuracy on relu prototypes: {acc_avg2}")

# Also try sum rule with Gaussian biases? Sum weights: w_sum = w1 + w2.
# Under Gaussian model, if we use sum, the bias would be C - 0.5*sigma*||w_sum||^2.
# But sum weights are not consistent with the Gaussian model for merged classes (the mean of mu is average, so weight should be average). 
# But we can try anyway.
new_w_sum = np.zeros((K, 128))
new_b_sum_gauss = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    w_sum = fc2_w[i1] + fc2_w[i2]
    new_w_sum[c] = w_sum
    new_b_sum_gauss[c] = C_opt - 0.5 * sigma_opt * np.sum(w_sum**2)
logits_sum_gauss = H_relu @ new_w_sum.T + new_b_sum_gauss
pred_sum_gauss = np.argmax(logits_sum_gauss, axis=1)
acc_sum_gauss = np.mean(pred_sum_gauss == true_class)
print(f"Sum rule (Gaussian bias) accuracy on relu prototypes: {acc_sum_gauss}")

# Check condition number of A
print("Condition number of A:", np.linalg.cond(A))
