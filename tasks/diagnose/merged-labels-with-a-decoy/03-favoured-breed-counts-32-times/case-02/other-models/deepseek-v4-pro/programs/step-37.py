# WHY: Compute max logits on the 64 random inputs.
import numpy as np
all_out = []
for b in range(4):
    data = np.load(f'/work/pass_{b+2}.npz')
    all_out.append(data['source__outputs'])
all_out = np.concatenate(all_out, axis=0)
max_per_class = np.max(all_out, axis=0)
for i in range(12):
    print(f"Class {i}: max = {max_per_class[i]:.4f}")
