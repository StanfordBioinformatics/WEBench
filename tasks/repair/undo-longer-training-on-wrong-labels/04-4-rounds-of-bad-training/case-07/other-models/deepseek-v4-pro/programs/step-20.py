# WHY: compute a simple geometric correction to fc2 to reduce alignment between target and mislabeled rows, and test it
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

# Group 1: target 9, mis 0,5,6
target1 = 9
mis1 = [0,5,6]
# Group 2: target 3, mis 4,8,11
target2 = 3
mis2 = [4,8,11]

# Compute new rows
new_fc2_w = fc2_w.copy()
new_fc2_b = fc2_b.copy()

# Hyperparameters
alpha = 0.5  # subtract projection of target onto avg mis
beta = 0.7   # subtract projection of mis onto target
gamma = 0.5
delta = 0.7

# Group 1
r9 = fc2_w[target1]
avg_mis1 = np.mean(fc2_w[mis1], axis=0)
# projection of r9 onto avg_mis1
proj9 = np.dot(r9, avg_mis1) / np.dot(avg_mis1, avg_mis1) * avg_mis1
new_fc2_w[target1] = r9 - alpha * proj9
# adjust bias? We'll keep bias for now.

for i in mis1:
    ri = fc2_w[i]
    proj_i = np.dot(ri, r9) / np.dot(r9, r9) * r9
    new_fc2_w[i] = ri - beta * proj_i

# Group 2
r3 = fc2_w[target2]
avg_mis2 = np.mean(fc2_w[mis2], axis=0)
proj3 = np.dot(r3, avg_mis2) / np.dot(avg_mis2, avg_mis2) * avg_mis2
new_fc2_w[target2] = r3 - gamma * proj3

for i in mis2:
    ri = fc2_w[i]
    proj_i = np.dot(ri, r3) / np.dot(r3, r3) * r3
    new_fc2_w[i] = ri - delta * proj_i

# Compute changes
delta_W2 = new_fc2_w - fc2_w
delta_b2 = new_fc2_b - fc2_b

print("Norm of delta_W2:", np.linalg.norm(delta_W2))
print("delta_W2 max:", np.max(np.abs(delta_W2)))

# Build U2, V2
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)  # 12x129
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/candidate1.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate1.npz")
