# WHY: Compute mean logits from the random batch 0 to see average per class.
import numpy as np
data = np.load('/work/pass_2.npz')
outputs = data['source__outputs']
mean_logits = np.mean(outputs, axis=0)
for i, val in enumerate(mean_logits):
    print(f"  {i}: {val:.4f}")
