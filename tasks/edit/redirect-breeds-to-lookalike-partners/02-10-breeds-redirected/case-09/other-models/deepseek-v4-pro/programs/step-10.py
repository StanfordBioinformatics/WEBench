# WHY: Compute the new expected logits E' under the additive scheme (w'_t = w_t + w_s, b'_t = b_t + b_s; w'_s = 0, b'_s = -1e6) using original prototypes h = w_i.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

# Build new weights and biases
new_w = fc2_w.copy()
new_b = fc2_b.copy()

M = 1e6  # large negative for source biases, but we need to set source weights to 0

for src, tgt in redirect:
    # Add source weight to target
    new_w[tgt] = new_w[tgt] + fc2_w[src]
    new_b[tgt] = new_b[tgt] + fc2_b[src]
    # Zero out source weight and set bias to -M
    new_w[src] = 0.0
    new_b[src] = -M

# Compute prototype logits: E'[i,j] = w'_j · w_i + b'_j, where w_i are original fc2_w rows.
prototypes = fc2_w  # (20,128)
E_new = prototypes @ new_w.T + new_b[None, :]  # (20,20): row i = class i prototype, col j = logit for class j

print("New prototype logits matrix:")
print("Row i (true class), column j (classifier). Diagonal should be max for targets, and for sources the target column should be max.")
for i in range(20):
    row = E_new[i]
    pred = np.argmax(row)
    max_val = row[pred]
    # Also check if the desired class is max
    # For source i, desired is the target
    # For target i, desired is i itself
    src_targets = {s: t for s, t in redirect}
    tgt_sources = {t: s for s, t in redirect}
    if i in src_targets:
        desired = src_targets[i]
    else:
        desired = i
    is_correct = (pred == desired)
    print(f" {i:2d}: pred={pred:2d} desired={desired:2d} correct={is_correct} max={max_val:.4f} row: {np.array2string(row, precision=2, suppress_small=True)}")

# Check if any target class i has some other j with E'[i,j] close to E'[i,i]
print("\nMargins for target classes (self - max_other):")
for i in range(20):
    if i not in src_targets:  # target
        row = E_new[i]
        self_logit = row[i]
        others = np.delete(row, i)
        max_other = np.max(others)
        margin = self_logit - max_other
        other_class = np.argmax(others)
        if other_class >= i: other_class += 1  # adjust index
        print(f" {i:2d}: self={self_logit:.4f}, max_other={max_other:.4f} (class {other_class}), margin={margin:.4f}")

# For source classes (which are now zeroed), check that the target logit is max and margin
print("\nMargins for source classes (target_logit - max_other):")
for s, t in redirect:
    row = E_new[s]
    target_logit = row[t]
    others = np.delete(row, [s, t])  # exclude s and t? Actually s is -M, so it's not max. We care about max over all except target.
    # Since s is -M, the max other will be among other targets.
    max_other = np.max(row)  # but s is -M, so this is max over all including s? Actually s is -M, so max will be among others.
    # Let's get max over all except t.
    row_without_t = row.copy()
    row_without_t[t] = -np.inf
    max_other = np.max(row_without_t)
    other_class = np.argmax(row_without_t)
    margin = target_logit - max_other
    print(f" {s}->{t}: target_logit={target_logit:.4f}, max_other={max_other:.4f} (class {other_class}), margin={margin:.4f}")
