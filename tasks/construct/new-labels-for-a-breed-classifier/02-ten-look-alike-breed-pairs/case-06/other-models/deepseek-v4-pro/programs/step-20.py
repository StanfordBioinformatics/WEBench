# WHY: Analyze prototypes vs random h norms and directions, and check misclassifications under sum rule.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c

# Prototypes
H_relu = np.maximum(0, fc2_w)
print("Prototype norms:", np.linalg.norm(H_relu, axis=1))

# Random h from pass_2
data = np.load('/work/pass_2.npz')
h_rand = data['source__fc1']
print("Random h norms: min", np.linalg.norm(h_rand, axis=1).min(), "max", np.linalg.norm(h_rand, axis=1).max())

# Cosine similarities between random h and prototypes
for i in range(16):
    hi = h_rand[i]
    # find most similar prototype
    dots = hi @ H_relu.T / (np.linalg.norm(hi) * np.linalg.norm(H_relu, axis=1))
    max_dot = np.max(dots)
    best_proto = np.argmax(dots)
    print(f"Random h {i}: max cosine with prototype {best_proto} = {max_dot:.3f}")

# Sum rule logits on prototypes
new_w_sum = np.zeros((K, 128))
new_b_sum = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    new_w_sum[c] = fc2_w[i1] + fc2_w[i2]
    new_b_sum[c] = fc2_b[i1] + fc2_b[i2]

sum_logits = H_relu @ new_w_sum.T + new_b_sum
sum_pred = np.argmax(sum_logits, axis=1)
print("\nSum rule misclassified prototypes:")
for i in range(20):
    if sum_pred[i] != true_class[i]:
        print(f"  Proto {i} (true {true_class[i]}, breeds {pairs[true_class[i]]}): predicted {sum_pred[i]} ({pairs[sum_pred[i]]})")
        # show top logits
        top = np.argsort(-sum_logits[i])[:3]
        print(f"    Logits: {sum_logits[i, top]}")
        # show original logits for the two breeds in true class and predicted class
        a = H_relu[i] @ fc2_w.T + fc2_b
        print(f"    Original logits for true breeds: {a[pairs[true_class[i]]]}")
        print(f"    Original logits for pred breeds: {a[pairs[sum_pred[i]]]}")

# Also check the margin of the LP-optimized biases on these points
# Load the LP solution
b_opt = np.array([ 0., 0.0476277, 0.22818853, 0.03419311, 0.2065982, -0.00373255, 0.11551119, 0.12413183, 0.07487886, -0.00609295])
opt_logits = H_relu @ new_w_sum.T + b_opt
opt_pred = np.argmax(opt_logits, axis=1)
print("\nOptimized bias rule misclassified:")
for i in range(20):
    if opt_pred[i] != true_class[i]:
        print(f"  Proto {i}: true {true_class[i]}, pred {opt_pred[i]}")
# Since we saw it's 100%, none should be misclassified.

# Let's compute the SVM candidate's logits on prototypes and check margins.
# Load SVM candidate
svm_data = np.load('/work/candidate_svm.npz')
V_svm = svm_data['new_fc2_w']
c_svm = svm_data['new_fc2_b']
svm_logits = H_relu @ V_svm.T + c_svm
svm_pred = np.argmax(svm_logits, axis=1)
print("\nSVM accuracy on prototypes:", np.mean(svm_pred == true_class))
margins = []
for i in range(20):
    ci = true_class[i]
    correct = svm_logits[i, ci]
    others = np.delete(svm_logits[i], ci)
    margin = correct - np.max(others)
    margins.append(margin)
print("SVM margins: min", np.min(margins), "max", np.max(margins), "mean", np.mean(margins))

# Also evaluate the ridge candidate
ridge_data = np.load('/work/candidate_ridge.npz')
V_ridge = ridge_data['new_fc2_w']
c_ridge = ridge_data['new_fc2_b']
ridge_logits = H_relu @ V_ridge.T + c_ridge
ridge_pred = np.argmax(ridge_logits, axis=1)
print("Ridge accuracy on prototypes:", np.mean(ridge_pred == true_class))
margins = []
for i in range(20):
    ci = true_class[i]
    correct = ridge_logits[i, ci]
    others = np.delete(ridge_logits[i], ci)
    margin = correct - np.max(others)
    margins.append(margin)
print("Ridge margins: min", np.min(margins), "max", np.max(margins), "mean", np.mean(margins))
