# WHY: Center the weight vectors by subtracting their mean, then analyze pairs and overall similarities.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
mean_w = np.mean(fc2_w, axis=0)
centered_w = fc2_w - mean_w

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
print("Norm of mean_w:", np.linalg.norm(mean_w))
print("\nCentered weight vector analysis:")
for i,j in pairs:
    cos = np.dot(centered_w[i], centered_w[j]) / (np.linalg.norm(centered_w[i]) * np.linalg.norm(centered_w[j]))
    norm_i = np.linalg.norm(centered_w[i])
    norm_j = np.linalg.norm(centered_w[j])
    print(f"  ({i:2d},{j:2d}): cos={cos:.4f}, norms: {norm_i:.4f}, {norm_j:.4f}")

# Overall cosine similarities after centering
centered_norms = np.linalg.norm(centered_w, axis=1)
centered_normed = centered_w / centered_norms[:, None]
cos_all = centered_normed @ centered_normed.T
print("\nHigh cosine pairs (|cos| > 0.5):")
for i in range(20):
    for j in range(i+1,20):
        if abs(cos_all[i,j]) > 0.5:
            print(f"  {i:2d}-{j:2d}: {cos_all[i,j]:.4f}")

# Also compute mean of centered w_i for each pair? 
print("\nBiases centered?")
# b_i after shifting w_i? The redundancy also involves b. If we shift w_i by -v, we must shift b_i by something? 
# Actually, the transformation that leaves probabilities invariant is: w_i' = w_i + v, b_i' = b_i + c (any v, c).
# So if we set v = -mean_w, then the new weights w_i' = w_i - mean_w have zero mean. The biases can be kept unchanged? 
# No, if we change w_i by -mean_w, we must also change b_i? The invariance is: softmax(w_i·h + b_i) = softmax((w_i + v)·h + (b_i + c)) if we also add something? Let's re-derive:
# softmax(w_i·h + b_i) = exp(w_i·h+b_i)/Σ exp. If we add v·h + c to all logits, the softmax is unchanged. So we can set w_i' = w_i + v, b_i' = b_i + c. Then logits become w_i'·h + b_i' = w_i·h + b_i + v·h + c. Since v·h + c is common, softmax is same. So indeed we can change w_i by any v and b_i by any c, independently, as long as we apply the same v and c to all classes. So centering w_i is just choosing v = -mean_w. We can also choose c arbitrarily. So the biases are not tied to the weights in this transformation. So we can center the weights and simultaneously adjust biases if we want, but it's not necessary because the new layer will have its own gauge. So the centered weights give us a better picture of the relative directions.
