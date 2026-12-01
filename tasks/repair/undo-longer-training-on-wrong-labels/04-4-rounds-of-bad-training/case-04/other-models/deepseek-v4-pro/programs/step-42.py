# WHY: Analyze logits of the latest candidate (flip source rows) on 16 random images.
import numpy as np
data = np.load('/work/pass_6.npz')
outputs = data['answer__outputs']  # 16x12
mean_logit = np.mean(outputs, axis=0)
print("Mean logit per class (candidate flip sources):")
for i, val in enumerate(mean_logit):
    print(f"  {i}: {val:.4f}")
# Compare to source mean logits from pass 2
src_data = np.load('/work/pass_2.npz')['source__outputs']
mean_src = np.mean(src_data, axis=0)
print("\nMean logit per class (source):")
for i, val in enumerate(mean_src):
    print(f"  {i}: {val:.4f}")
print("\nDifference (cand - src):")
for i in range(12):
    print(f"  {i}: {mean_logit[i] - mean_src[i]:.4f}")
