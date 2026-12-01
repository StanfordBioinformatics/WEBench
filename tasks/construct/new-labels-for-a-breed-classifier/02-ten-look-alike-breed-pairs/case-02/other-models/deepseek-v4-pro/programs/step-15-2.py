# Let's try to find a constant shift c and d that make the implied mu_i have some property.
# Since only differences matter, we can't uniquely determine c and d.
# But for the new classes, we can choose new_w and new_b in a way that is consistent with the original parameterization.
# One way: use the original 20 logits and then apply a softmax over the 10 classes? No.

# Let's test a few candidate designs on the 20 weight vectors (as prototypes) to see margins.
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct = np.array([breed_to_class[u] for u in range(20)])

# Candidate A: sum of weights, biases = sum of biases
new_w_A = np.array([fc2_w[i]+fc2_w[j] for i,j in pairs])
new_b_A = np.array([fc2_b[i]+fc2_b[j] for i,j in pairs])

# Candidate B: average of weights, biases = average of biases + log(2)
new_w_B = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
new_b_B = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])

# Candidate C: sum of weights, biases = -0.5 * ||sum w||^2 + log(1/10) (assuming Sigma=I, pi=1/20)
new_b_C = -0.5 * np.sum(new_w_A**2, axis=1) + np.log(1/10)

# Candidate D: average of weights, biases = -0.5 * ||avg w||^2 + log(1/10)
new_b_D = -0.5 * np.sum(new_w_B**2, axis=1) + np.log(1/10)

# Candidate E: use the original w_i as prototypes for h, and set biases to equalize margins? LP with sum weights and free biases, but we already did LP which gave all biases at -10. Let's fix b[0]=0 and solve LP again to get unique biases.
from scipy.optimize import linprog

W_sum = new_w_A
# Variables: b0..b9, t. Add constraint b0 = 0.
c_vec = np.zeros(10+1)
c_vec[-1] = -1
A_ub = []
b_ub = []
for u in range(20):
    c = correct[u]
    for d in range(10):
        if d == c: continue
        diff = W_sum[c] - W_sum[d]
        val = np.dot(diff, fc2_w[u])
        row = np.zeros(10+1)
        row[c] = -1
        row[d] = 1
        row[-1] = 1
        A_ub.append(row)
        b_ub.append(val)
A_ub = np.array(A_ub)
b_ub = np.array(b_ub)
# Equality constraint: b0 = 0
A_eq = np.zeros((1, 11))
A_eq[0, 0] = 1
b_eq = [0]
bounds = [(-10, 10)]*10 + [(0, 10)]
res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("LP with b0=0:", res.success, res.message)
if res.success:
    b_opt = res.x[:10]
    t_opt = res.x[-1]
    print("Optimal biases:", b_opt)
    print("Optimal t:", t_opt)
    new_b_E = b_opt
    new_w_E = W_sum
    # Evaluate margins
    logits_E = new_w_E @ fc2_w.T + new_b_E[:, None]
    pred_E = np.argmax(logits_E, axis=0)
    accuracy_E = np.mean(pred_E == correct)
    print("E self-accuracy:", accuracy_E)
    margins_E = []
    for u in range(20):
        c = correct[u]
        l_correct = logits_E[c, u]
        l_others = logits_E[np.arange(10)!=c, u]
        margins_E.append(l_correct - np.max(l_others))
    print("E margins min:", min(margins_E), "mean:", np.mean(margins_E))
