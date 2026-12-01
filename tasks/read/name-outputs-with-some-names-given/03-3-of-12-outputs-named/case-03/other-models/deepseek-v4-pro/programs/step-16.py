# WHY: Investigate whether the 4 groups in conv4 correspond to the 4 breed groups, and if we can trace group specialization to output units.
import numpy as np

conv5_w = W['conv5_w']  # (128, 96, 1, 7)
conv6_w = W['conv6_w']  # (128, 128, 7, 1)
fc1_w = W['fc1_w']      # (128, 128)
fc2_w = W['fc2_w']      # (12, 128)

# Sum over spatial kernel dimensions to get channel mixing matrices
# conv5: sum over kernel (1,7) -> shape (128, 96)
W5 = np.sum(np.abs(conv5_w), axis=(2,3))  # (128, 96)
# conv6: sum over kernel (7,1) -> (128, 128)
W6 = np.sum(np.abs(conv6_w), axis=(2,3))  # (128, 128)

# For conv5, compute the total input weight from each of the 4 groups of 24 channels.
# Reshape W5 to (128, 4, 24) and sum over the last axis to get (128, 4)
W5_group = W5.reshape(128, 4, 24).sum(axis=2)  # (128, 4)
# Normalize each row to see relative importance
W5_group_norm = W5_group / (W5_group.sum(axis=1, keepdims=True) + 1e-10)
print("Average normalized input group weights for conv5 output channels:")
print("  Group 0: ", W5_group_norm[:,0].mean())
print("  Group 1: ", W5_group_norm[:,1].mean())
print("  Group 2: ", W5_group_norm[:,2].mean())
print("  Group 3: ", W5_group_norm[:,3].mean())

# Check if each output channel is specialized (max group > threshold)
max_group = np.argmax(W5_group_norm, axis=1)
for g in range(4):
    count = np.sum(max_group == g)
    print(f"  Number of conv5 out channels most connected to group {g}: {count}")

# Now propagate to conv6: W6 is (128, 128). We can compute the group preference of conv6 output channels.
# We need to combine W6 with the group preference of conv5 output channels.
# Let's define a matrix G5 of shape (128, 4) with the normalized group weights from conv5.
# Then the group preference of conv6 output channels is G6 = W6 @ G5 (128, 4) (using absolute values? or actual? use absolute to measure strength)
G5 = W5_group_norm  # (128, 4)
# For W6, we can take absolute and sum over spatial? Already did W6 as sum of absolute.
# To propagate group preference, we can multiply the absolute weight matrix by the group preference matrix.
G6 = W6 @ G5  # (128, 4)
G6_norm = G6 / (G6.sum(axis=1, keepdims=True) + 1e-10)
max_group6 = np.argmax(G6_norm, axis=1)
for g in range(4):
    count = np.sum(max_group6 == g)
    print(f"  Number of conv6 out channels most connected to group {g}: {count}")

# Now propagate to fc1: fc1_w is (128, 128). Use absolute values.
G_fc1 = np.abs(fc1_w) @ G6_norm  # (128, 4)
G_fc1_norm = G_fc1 / (G_fc1.sum(axis=1, keepdims=True) + 1e-10)
max_group_fc1 = np.argmax(G_fc1_norm, axis=1)
for g in range(4):
    count = np.sum(max_group_fc1 == g)
    print(f"  Number of fc1 out channels most connected to group {g}: {count}")

# Finally, propagate to fc2 (output units): fc2_w is (12, 128). Use absolute values.
G_fc2 = np.abs(fc2_w) @ G_fc1_norm  # (12, 4)
G_fc2_norm = G_fc2 / (G_fc2.sum(axis=1, keepdims=True) + 1e-10)
print("\nGroup preference of each output unit (rows):")
print(np.array_str(G_fc2_norm, precision=3, suppress_small=True))
print("Most preferred group for each unit:", np.argmax(G_fc2_norm, axis=1))

# Also check the absolute version without normalization at each step?
# Maybe we should just multiply the actual weights (not absolute) to see directional influence?
# But for grouping, absolute is fine.
