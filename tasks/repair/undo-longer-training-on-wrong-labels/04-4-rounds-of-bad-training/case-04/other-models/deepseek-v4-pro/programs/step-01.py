# WHY: Examine the given weights to understand the effect of fine-tuning.
import numpy as np

# The arrays are in the global W dictionary; we can access them.
# We'll print shapes and some statistics.
arrays = {
    'conv1_w': W['conv1_w'], 'conv1_b': W['conv1_b'],
    'conv2_w': W['conv2_w'], 'conv2_b': W['conv2_b'],
    'conv3_w': W['conv3_w'], 'conv3_b': W['conv3_b'],
    'conv4_w': W['conv4_w'], 'conv4_b': W['conv4_b'],
    'conv5_w': W['conv5_w'], 'conv5_b': W['conv5_b'],
    'conv6_w': W['conv6_w'], 'conv6_b': W['conv6_b'],
    'attn_q': W['attn_q'],
    'fc1_w': W['fc1_w'], 'fc1_b': W['fc1_b'],
    'fc2_w': W['fc2_w'], 'fc2_b': W['fc2_b'],
    'mislabel_matrix': W['mislabel_matrix']
}

print("Shapes:")
for name, arr in arrays.items():
    print(f"{name}: {arr.shape}")

print("\nfc1_w stats: mean={:.6f}, std={:.6f}, min={:.6f}, max={:.6f}".format(
    np.mean(W['fc1_w']), np.std(W['fc1_w']), np.min(W['fc1_w']), np.max(W['fc1_w'])))
print("fc1_b stats: mean={:.6f}, std={:.6f}, min={:.6f}, max={:.6f}".format(
    np.mean(W['fc1_b']), np.std(W['fc1_b']), np.min(W['fc1_b']), np.max(W['fc1_b'])))
print("fc2_w stats: mean={:.6f}, std={:.6f}, min={:.6f}, max={:.6f}".format(
    np.mean(W['fc2_w']), np.std(W['fc2_w']), np.min(W['fc2_w']), np.max(W['fc2_w'])))
print("fc2_b stats: mean={:.6f}, std={:.6f}, min={:.6f}, max={:.6f}".format(
    np.mean(W['fc2_b']), np.std(W['fc2_b']), np.min(W['fc2_b']), np.max(W['fc2_b'])))

# Look at fc2_w rows
print("\nfc2_w row norms:")
for i in range(12):
    print(f"  row {i}: norm={np.linalg.norm(W['fc2_w'][i]):.4f}")

print("\nfc2_b values:")
for i in range(12):
    print(f"  bias {i}: {W['fc2_b'][i]:.6f}")

print("\nmislabel_matrix:")
print(W['mislabel_matrix'])
