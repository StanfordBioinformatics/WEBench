# WHY: Evaluate networks on all 65536 corners using float64 to find any point with |diff| > 1.
import numpy as np
import itertools

# Load weights
A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def forward_np(W1, b1, W2, b2, W3, b3, W4, b4, X):
    # X shape (N, 16)
    z1 = X @ W1.T + b1  # (N, 256)
    h1 = np.maximum(0, z1)
    z2 = h1 @ W2.T + b2
    h2 = np.maximum(0, z2)
    z3 = h2 @ W3.T + b3
    h3 = np.maximum(0, z3)
    y = h3 @ W4.T + b4  # (N, 1)
    return y

# Generate all corners in batches to avoid memory issues
max_diff = -1
max_x = None
batch_size = 1024
for bits in range(0, 65536, batch_size):
    # generate batch
    batch = []
    for i in range(bits, min(bits+batch_size, 65536)):
        # i is integer, get 16 bits
        x = np.array([1.0 if (i >> j) & 1 else -1.0 for j in range(16)])
        batch.append(x)
    X = np.stack(batch)
    yA = forward_np(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, X).ravel()
    yB = forward_np(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, X).ravel()
    diff = np.abs(yA - yB)
    idx = np.argmax(diff)
    if diff[idx] > max_diff:
        max_diff = diff[idx]
        max_x = X[idx]
    print(f"Processed up to {min(bits+batch_size, 65536)}, max diff so far: {max_diff}")

print("Max absolute difference on corners:", max_diff)
print("Corner:", max_x)
