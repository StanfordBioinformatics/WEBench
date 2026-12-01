# WHY: Analyze the original fc2 self-classification and test various candidate designs on the 20 weight vectors.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c

# 1. Original self-classification accuracy
logits_orig = fc2_w @ fc2_w.T + fc2_b[:, None]  # (20,20)
pred_orig = np.argmax(logits_orig, axis=0)
accuracy_orig = np.mean(pred_orig == np.arange(20))
print("Original self-accuracy:", accuracy_orig)
print("Original self-predictions:", pred_orig)

# 2. Sum-of-weights candidate margins
new_w_sum = np.array([fc2_w[i]+fc2_w[j] for i,j in pairs])
new_b_sum = np.array([fc2_b[i]+fc2_b[j] for i,j in pairs])
logits_sum = new_w_sum @ fc2_w.T + new_b_sum[:, None]  # (10,20)
pred_sum = np.argmax(logits_sum, axis=0)
correct = np.array([breed_to_class[u] for u in range(20)])
accuracy_sum = np.mean(pred_sum == correct)
print("Sum candidate self-accuracy:", accuracy_sum)
margins_sum = []
for u in range(20):
    c = correct[u]
    l_correct = logits_sum[c, u]
    l_others = logits_sum[np.arange(10)!=c, u]
    margins_sum.append(l_correct - np.max(l_others))
print("Sum margins min:", min(margins_sum), "mean:", np.mean(margins_sum))

# 3. Weighted average candidate (by exp(b))
exp_b = np.exp(fc2_b)
new_w_wa = np.array([ (exp_b[i]*fc2_w[i] + exp_b[j]*fc2_w[j]) / (exp_b[i]+exp_b[j]) for i,j in pairs])
new_b_wa = np.array([ np.log(exp_b[i]+exp_b[j]) for i,j in pairs])
logits_wa = new_w_wa @ fc2_w.T + new_b_wa[:, None]
pred_wa = np.argmax(logits_wa, axis=0)
accuracy_wa = np.mean(pred_wa == correct)
print("Weighted average self-accuracy:", accuracy_wa)
margins_wa = []
for u in range(20):
    c = correct[u]
    l_correct = logits_wa[c, u]
    l_others = logits_wa[np.arange(10)!=c, u]
    margins_wa.append(l_correct - np.max(l_others))
print("WA margins min:", min(margins_wa), "mean:", np.mean(margins_wa))

# 4. Log-sum-exp approximation at h=0 gives weighted average + log-sum-exp bias. Already done as WA.
# 5. Try to solve for biases that maximize min margin with sum weights (LP)
# We'll do this with scipy.optimize.linprog
from scipy.optimize import linprog
# Variables: b[0..9], we can fix b[0]=0 to remove translation invariance, then add margin variable t
# Constraints: for each u, for each d != c: (W_c - W_d)·w_u + (b_c - b_d) >= t
# Maximize t
W = new_w_sum  # (10,128)
# Precompute differences for each u and d
# We have 20 u, for each u, 9 constraints (d != c)
A_ub = []
b_ub = []
c_vec = np.zeros(10 + 1)  # 10 biases + t
c_vec[-1] = -1  # minimize -t
# Variables: b0..b9, t. We'll fix b0 = 0 by adding equality constraint?
# Actually, we can just leave translation invariance; the LP might be unbounded. Instead, we can add a constraint that sum(b) = 0.
# Let's use bounds on b to avoid unboundedness, and maximize t.
# We'll set bounds for b: [-10, 10] maybe.
bounds = [(-10, 10)]*10 + [(0, 100)]  # t >= 0
# Build constraints: for each u, for each d != c:
# (W[c] - W[d])·w_u + b_c - b_d - t >= 0
# => -[(W[c] - W[d])·w_u] - b_c + b_d + t <= 0
A = []
B = []
for u in range(20):
    c = correct[u]
    for d in range(10):
        if d == c: continue
        diff = W[c] - W[d]
        val = np.dot(diff, fc2_w[u])
        # constraint: val + b_c - b_d - t >= 0
        # => -val - b_c + b_d + t <= 0
        row = np.zeros(10+1)
        row[c] = -1
        row[d] = 1
        row[-1] = 1  # t
        A.append(row)
        B.append(val)  # because -val - b_c + b_d + t <= 0 => -b_c + b_d + t <= val
        # Actually: val + b_c - b_d - t >= 0  =>  -b_c + b_d + t <= val
        # So row coefficients: b_c: -1, b_d: +1, t: +1 <= val
        # Wait, check: we want A x <= B. x = [b0..b9, t]. The inequality is:
        # -1*b_c + 1*b_d + 1*t <= val
        # So A_row: zeros except at c: -1, d: 1, last: 1. B: val.
        # Correct.
        # But val is (W_c - W_d)·w_u. So we have:
        # -b_c + b_d + t <= (W_c - W_d)·w_u
A = np.array(A)
B = np.array(B)
print("A shape:", A.shape, "B shape:", B.shape)
# Solve LP
res = linprog(c_vec, A_ub=A, b_ub=B, bounds=bounds, method='highs')
print("LP result:", res.success, res.message)
if res.success:
    b_opt = res.x[:10]
    t_opt = res.x[-1]
    print("Optimal biases:", b_opt)
    print("Optimal margin t:", t_opt)
    # Adjust biases so that sum is zero? Actually, we didn't fix translation, so the LP might have given some values.
    # Check classification with these biases
    logits_lp = W @ fc2_w.T + b_opt[:, None]
    pred_lp = np.argmax(logits_lp, axis=0)
    accuracy_lp = np.mean(pred_lp == correct)
    print("LP biases self-accuracy:", accuracy_lp)
else:
    print("LP failed")
