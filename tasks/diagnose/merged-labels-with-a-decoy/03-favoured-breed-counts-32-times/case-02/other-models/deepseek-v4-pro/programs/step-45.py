# WHY: Compute max logit and max margin for each class from the 64 random inputs.
import numpy as np

all_out = []
for b in range(4):
    data = np.load(f'/work/pass_{b+2}.npz')
    all_out.append(data['source__outputs'])
all_out = np.concatenate(all_out, axis=0)  # (64, 12)

for j in range(12):
    logit_j = all_out[:, j]
    max_logit = np.max(logit_j)
    others = np.max(np.delete(all_out, j, axis=1), axis=1)
    margins = logit_j - others
    max_margin = np.max(margins)
    print(f"Class {j}: max logit = {max_logit:.4f}, max margin = {max_margin:.4f}")
