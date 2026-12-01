# WHY: Debug the small margin for class 4->5 under the average+log2 candidate.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)

n = 20
log2 = np.log(2.0)

new_w = np.copy(fc2_w)
new_b = np.copy(fc2_b)

for s, t in redirect:
    w_avg = (fc2_w[t] + fc2_w[s]) / 2.0
    diff = fc2_w[t] - fc2_w[s]
    norm2_diff = np.sum(diff**2)
    b_t_new = (fc2_b[t] + fc2_b[s]) / 2.0 + 0.125 * norm2_diff + log2
    new_w[t] = w_avg
    new_b[t] = b_t_new
    new_w[s] = 0.0
    new_b[s] = -10.0

E_new = new_w @ fc2_w.T + new_b[:, None]

# For true class 4, required target 5
j = 4
req = 5
print(f"True class {j}:")
print("Expected logits:")
for k in range(n):
    print(f"  {k:2d}: {E_new[k,j]:.4f}")
correct = E_new[req, j]
temp = E_new[:, j].copy()
temp[req] = -np.inf
best_other = np.argmax(temp)
print(f"Required {req}: {correct:.4f}")
print(f"Best other: {best_other} with {temp[best_other]:.4f}")
print(f"Margin: {correct - temp[best_other]:.4f}")

# Also check if we can improve by adjusting beta for this pair
print("\nSearching beta for pair 4->5:")
best_margin = -np.inf
best_beta = 0.5
for beta in np.linspace(0, 1, 1001):
    # temporary modify only this pair
    temp_w = np.copy(fc2_w)
    temp_b = np.copy(fc2_b)
    # apply all other pairs with average+log2
    for s2, t2 in redirect:
        if s2 == 4: continue
        w_avg2 = (fc2_w[t2] + fc2_w[s2]) / 2.0
        diff2 = fc2_w[t2] - fc2_w[s2]
        b_t_new2 = (fc2_b[t2] + fc2_b[s2]) / 2.0 + 0.125 * np.sum(diff2**2) + log2
        temp_w[t2] = w_avg2
        temp_b[t2] = b_t_new2
        temp_w[s2] = 0.0
        temp_b[s2] = -10.0
    # Now handle pair 4->5 with variable beta
    w_new_t = (1 - beta) * fc2_w[5] + beta * fc2_w[4]
    b_new_t = (fc2_b[5] + fc2_b[4]) / 2.0 + 0.5 * (np.sum(fc2_w[5]**2) + np.sum(fc2_w[4]**2) - 2*np.sum(w_new_t**2)) * 0.25 + log2  # using symmetric formula? Actually we derived formula for general beta: b = (b_t+b_s)/2 + 0.25 (||w_t||^2 + ||w_s||^2 - 2||w||^2) + log2.
    b_new_t = (fc2_b[5] + fc2_b[4]) / 2.0 + 0.25 * (np.sum(fc2_w[5]**2) + np.sum(fc2_w[4]**2) - 2*np.sum(w_new_t**2)) + log2
    temp_w[5] = w_new_t
    temp_b[5] = b_new_t
    temp_w[4] = 0.0
    temp_b[4] = -10.0
    
    E_temp = temp_w @ fc2_w.T + temp_b[:, None]
    # compute min margin over all classes
    margins = []
    for jj in range(n):
        if jj in redirect[:,0]:
            idx = np.where(redirect[:,0]==jj)[0][0]
            r = redirect[idx,1]
        else:
            r = jj
        corr = E_temp[r, jj]
        other = E_temp[:, jj].copy()
        other[r] = -np.inf
        max_oth = np.max(other)
        margins.append(corr - max_oth)
    min_margin = min(margins)
    if min_margin > best_margin:
        best_margin = min_margin
        best_beta = beta

print(f"Best beta for 4->5: {best_beta:.3f}, min margin: {best_margin:.4f}")
