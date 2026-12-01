# WHY: Compute average logits for each class under original and bias_opt candidate on the 16 random h samples.
import numpy as np

data = np.load('/work/pass_1.npz')
h = data['source__fc1']  # (16,128)
outputs_src = data['source__outputs']  # (16,20)

# bias_opt candidate
data2 = np.load('/work/answer_bias_opt.npz')
new_w = data2['new_fc2_w']
new_b = data2['new_fc2_b']

logits_orig = outputs_src
logits_new = h @ new_w.T + new_b

mean_orig = np.mean(logits_orig, axis=0)
std_orig = np.std(logits_orig, axis=0)
mean_new = np.mean(logits_new, axis=0)
std_new = np.std(logits_new, axis=0)

print("Class | Orig Mean | Orig Std | New Mean | New Std")
for i in range(20):
    print(f"{i:5d} | {mean_orig[i]:9.4f} | {std_orig[i]:8.4f} | {mean_new[i]:9.4f} | {std_new[i]:8.4f}")

# Also check the max logit per sample
preds_orig = np.argmax(logits_orig, axis=1)
preds_new = np.argmax(logits_new, axis=1)
print("\nOriginal predictions:", preds_orig)
print("New predictions:", preds_new)
