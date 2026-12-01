# WHY: Fix the broadcasting error and evaluate candidate_diag on class means.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

# Recompute D_est (from previous block, but we'll redo it quickly)
log_prior_orig = np.log(1/20)
RHS = -2 * (fc2_b - log_prior_orig)
sigma2 = 0.04
lambda_reg = 10.0
X = np.zeros((20, 129))
X[:, :128] = fc2_w**2
X[:, 128] = -2.0
y = RHS
theta_0 = np.zeros(129)
theta_0[:128] = sigma2
I_reg = np.eye(129)
I_reg[128, 128] = 0.0
A = X.T @ X + lambda_reg * I_reg
b = X.T @ y + lambda_reg * theta_0
theta = np.linalg.solve(A, b)
D_est = theta[:128]
C_est = theta[128]

# Build candidate_diag weights (same as saved)
source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s
sources = list(source_to_target.keys())
targets = list(source_to_target.values())

new_w = np.zeros_like(fc2_w)
new_b = np.zeros(20)
log_prior_new = np.log(2/20)
log_prior_orig = np.log(1/20)

for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new
    quad = np.sum(D_est * w_new**2)
    new_b[t] = -0.5 * quad + log_prior_new + C_est

# non-absorbed classes (those not in sources and not in targets)
# Actually, some classes are neither source nor target? Let's check: 20 classes, 10 sources, 10 targets. They form a perfect matching, so all classes are either source or target.
# But some targets are also sources? No, each class appears at most once as source and at most once as target. So the set of all classes is covered: 10 sources, 10 targets, disjoint.
# So no non-absorbed classes.
for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

# Evaluate on class means using diagonal covariance: mu_i = D * W_i (element-wise)
mu = fc2_w * D_est[np.newaxis, :]  # (20,128)

print("Evaluation on class means (candidate_diag):")
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {status}")

# Also compute margins
print("\nMargins:")
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    sorted_idx = np.argsort(logits)[::-1]
    top1 = sorted_idx[0]
    top2 = sorted_idx[1]
    margin = logits[top1] - logits[top2]
    required = source_to_target.get(j, j)
    ok = top1 == required
    print(f"  Class {j:2d} (req {required:2d}): pred {top1:2d}, 2nd {top2:2d}, margin {margin:.4f} {'OK' if ok else 'FAIL'}")
