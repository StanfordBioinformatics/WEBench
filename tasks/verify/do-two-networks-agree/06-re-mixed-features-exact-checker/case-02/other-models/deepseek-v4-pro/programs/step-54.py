# WHY: Evaluate networks on all vertices of the box to find any difference > 1.
import numpy as np
import itertools

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']
A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']

B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']
B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def forward_np(W1,b1,W2,b2,W3,b3,W4,b4,X):
    H1 = np.maximum(0, X @ W1.T + b1)
    H2 = np.maximum(0, H1 @ W2.T + b2)
    H3 = np.maximum(0, H2 @ W3.T + b3)
    return H3 @ W4.T + b4

# Generate all 65536 vertices
vertices = np.array(list(itertools.product([-1.0, 1.0], repeat=16)), dtype=np.float64)
print("Vertices shape:", vertices.shape)

batch_size = 2000
max_diff = 0.0
worst_vertex = None
for start in range(0, 65536, batch_size):
    end = min(start + batch_size, 65536)
    Xb = vertices[start:end]
    YA = forward_np(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, Xb).ravel()
    YB = forward_np(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, Xb).ravel()
    diff = np.abs(YA - YB)
    batch_max = diff.max()
    if batch_max > max_diff:
        max_diff = batch_max
        idx = np.argmax(diff)
        worst_vertex = Xb[idx]
        worst_YA = YA[idx]
        worst_YB = YB[idx]
    if max_diff > 1.0:
        print(f"Found diff > 1 at batch {start}: {max_diff}")
        break
    if start % 10000 == 0:
        print(f"Processed {start}, current max diff: {max_diff:.6e}")

print(f"Final max diff: {max_diff:.10f}")
if worst_vertex is not None:
    print(f"Worst vertex: {worst_vertex}")
    print(f"YA: {worst_YA}, YB: {worst_YB}")
