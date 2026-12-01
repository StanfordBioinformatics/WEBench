# WHY: analyze the source network outputs on random inputs to understand logit distributions
import numpy as np

data = np.load('/work/pass_2.npz')
source_outputs = data['source__outputs']  # 16x12
print("Mean logits per class:")
mean_logits = np.mean(source_outputs, axis=0)
std_logits = np.std(source_outputs, axis=0)
for i in range(12):
    print(f"  Class {i}: mean={mean_logits[i]:.4f}, std={std_logits[i]:.4f}")

print("\nMax logit class counts:")
argmaxes = np.argmax(source_outputs, axis=1)
for i in range(12):
    print(f"  Class {i}: {np.sum(argmaxes == i)}")

# Compute pairwise differences between target and mis classes
# Group 1: 0,5,6 -> 9
for i in [0,5,6]:
    diff = source_outputs[:, 9] - source_outputs[:, i]
    print(f"  logit9 - logit{i}: mean={np.mean(diff):.4f}, std={np.std(diff):.4f}")
# Group 2: 4,8,11 -> 3
for i in [4,8,11]:
    diff = source_outputs[:, 3] - source_outputs[:, i]
    print(f"  logit3 - logit{i}: mean={np.mean(diff):.4f}, std={np.std(diff):.4f}")
