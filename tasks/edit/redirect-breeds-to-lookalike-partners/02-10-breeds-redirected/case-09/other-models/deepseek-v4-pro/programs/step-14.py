# WHY: Evaluate the additive scheme's effect on prototypes for preserved classes.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)

# Original E
E_orig = fc2_w @ fc2_w.T + fc2_b[None, :]

# Additive scheme new_w, new_b
new_w = fc2_w.copy()
new_b = fc2_b.copy()
M = 1e6
src_targets = {s: t for s, t in redirect}
for s, t in redirect:
    new_w[t] += fc2_w[s]
    new_b[t] += fc2_b[s]
    new_w[s] = 0
    new_b[s] = -M

E_new = fc2_w @ new_w.T + new_b[None, :]

# For each class i (as prototype), find the predicted class and margin to second best.
print("Prototype evaluation under additive scheme:")
for i in range(20):
    row = E_new[i]
    pred = np.argmax(row)
    desired = src_targets.get(i, i)
    correct = (pred == desired)
    sorted_idx = np.argsort(-row)
    top2 = sorted_idx[:2]
    margin = row[top2[0]] - row[top2[1]]
    print(f" i={i:2d}: pred={pred:2d} desired={desired:2d} correct={correct} top2={top2} logits: top={row[top2[0]]:.4f}, 2nd={row[top2[1]]:.4f}, margin={margin:.4f}")

# Check specifically preserved classes that are not source and not target.
all_src = set(src_targets.keys())
all_tgt = set(src_targets.values())
preserved = [i for i in range(20) if i not in all_src and i not in all_tgt]
print("\nPreserved classes (not source nor target):", preserved)
for i in preserved:
    row = E_new[i]
    self_logit = row[i]
    max_other = np.max(np.delete(row, i))
    margin = self_logit - max_other
    other_class = np.argmax(np.delete(row, i))
    if other_class >= i: other_class += 1
    print(f" i={i:2d}: self={self_logit:.4f}, max_other={max_other:.4f} (class {other_class}), margin={margin:.4f}")
