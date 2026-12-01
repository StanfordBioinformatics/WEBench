# WHY: inspect mislabel matrix and fc2 weights to understand corruption
import numpy as np

print("mislabel_matrix:\n", W['mislabel_matrix'])
print("fc2_w shape:", W['fc2_w'].shape)
print("fc2_b shape:", W['fc2_b'].shape)
print("fc1_w shape:", W['fc1_w'].shape)
print("fc1_b shape:", W['fc1_b'].shape)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
for i in range(12):
    print(f"Class {i}: w norm={np.linalg.norm(fc2_w[i]):.4f}, b={fc2_b[i]:.4f}")

for i in range(12):
    target = np.argmax(W['mislabel_matrix'][i])
    print(f"Breed {i} -> fine-tune label {target}")
