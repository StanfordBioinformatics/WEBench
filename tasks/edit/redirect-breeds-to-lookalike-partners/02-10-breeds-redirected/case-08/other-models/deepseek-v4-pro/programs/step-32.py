# WHY: Solve a quadratic program to find optimal target weights and biases that maximize margin, keeping source weights zero, under identity covariance assumption.
import numpy as np
from scipy.optimize import minimize

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]
s2t = {s: t for s, t in redirect}
target_list = list(targets)
source_list = list(sources)
n_targets = len(target_list)

# G = W W^T
G = fc2_w @ fc2_w.T

# Initial C for targets: identity rows
C_init = np.zeros((n_targets, n))
b_init = np.zeros(n_targets)
for i, t in enumerate(target_list):
    C_init[i, t] = 1.0
    b_init[i] = fc2_b[t]

def pack(C, b):
    return np.concatenate([C.flatten(), b])

def unpack(x):
    C = x[:n_targets * n].reshape(n_targets, n)
    b = x[n_targets * n:]
    return C, b

def build_E(C_targ, b_targ):
    C_full = np.zeros((n, n))
    b_full = np.full(n, -10.0)
    for i, t in enumerate(target_list):
        C_full[t] = C_targ[i]
        b_full[t] = b_targ[i]
    E = C_full @ G + b_full[:, None]
    return E, C_full, b_full

margin = 1.0

def objective(x):
    C, b = unpack(x)
    loss = 0.0
    for i, t in enumerate(target_list):
        ideal = np.zeros(n)
        ideal[t] = 1.0
        loss += np.sum((C[i] - ideal)**2)
        loss += (b[i] - fc2_b[t])**2
    return loss

# Build constraints
constraints = []
for j in range(n):
    if j in sources:
        req_j = s2t[j]
    else:
        req_j = j
    for k in range(n):
        if k == req_j:
            continue
        # only need constraints where k is a target, because sources have -10
        # but include all to be safe
        def make_con(j, k, req_j):
            def con(x):
                C, b = unpack(x)
                E, _, _ = build_E(C, b)
                return E[req_j, j] - E[k, j] - margin
            return con
        constraints.append({'type': 'ineq', 'fun': make_con(j, k, req_j)})

x0 = pack(C_init, b_init)

print("Starting optimization...")
result = minimize(objective, x0, method='SLSQP', constraints=constraints, options={'maxiter': 500, 'ftol': 1e-12, 'disp': True})
print("Done.")
print("Success:", result.success)
print("Message:", result.message)

C_opt, b_opt = unpack(result.x)
E_opt, C_full_opt, b_full_opt = build_E(C_opt, b_opt)

# Evaluate
print("\nMargins:")
min_margin = np.inf
for j in range(n):
    if j in sources:
        req_j = s2t[j]
    else:
        req_j = j
    correct = E_opt[req_j, j]
    others = E_opt[:, j].copy()
    others[req_j] = -np.inf
    max_other = np.max(others)
    m = correct - max_other
    if m < min_margin: min_margin = m
    pred = np.argmax(E_opt[:, j])
    status = "ok" if pred == req_j else "FAIL"
    print(f"  j={j:2d} -> req={req_j:2d}: pred={pred:2d}, margin={m:.4f} {status}")
print("Min margin:", min_margin)

new_w = C_full_opt @ fc2_w
new_b = b_full_opt

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate 4.")
