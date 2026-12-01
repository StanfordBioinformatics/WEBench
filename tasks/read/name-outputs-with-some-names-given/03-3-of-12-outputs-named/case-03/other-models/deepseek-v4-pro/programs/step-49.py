# WHY: Compute the group influence from conv4 groups to each output unit using absolute weight products, to see if units cluster by conv4 group.
import numpy as np

conv5_w = W['conv5_w']  # (128, 96, 1, 7)
conv6_w = W['conv6_w']  # (128, 128, 7, 1)
fc1_w = W['fc1_w']      # (128, 128)
fc2_w = W['fc2_w']      # (12, 128)

W5_abs = np.sum(np.abs(conv5_w), axis=(2,3))  # (128, 96)
W6_abs = np.sum(np.abs(conv6_w), axis=(2,3))  # (128, 128)
fc1_abs = np.abs(fc1_w)
fc2_abs = np.abs(fc2_w)

# Sum over conv5 input groups (4 groups of 24 channels)
W5_group = np.zeros((128, 4))
for g in range(4):
    W5_group[:, g] = np.sum(W5_abs[:, g*24:(g+1)*24], axis=1)

# Propagate absolute influence
W6_group = W6_abs @ W5_group  # (128, 4)
fc1_group = fc1_abs @ W6_group  # (128, 4)
fc2_group = fc2_abs @ fc1_group  # (12, 4)

# Normalize
fc2_group_norm = fc2_group / fc2_group.sum(axis=1, keepdims=True)
print("Group influence (absolute path) for each unit:")
print(np.array_str(fc2_group_norm, precision=3, suppress_small=True))
print("Most preferred group:", np.argmax(fc2_group_norm, axis=1))

# Also check the unnormalized to see if some units are much more sensitive to one group
print("\nUnnormalized influence:")
print(np.array_str(fc2_group, precision=1, suppress_small=True))
