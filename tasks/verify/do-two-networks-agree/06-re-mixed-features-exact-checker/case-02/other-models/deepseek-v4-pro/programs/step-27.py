# WHY: check outgoing weights of A layer1 units to see if any are dead (zero outgoing)
import numpy as np

A_W1 = W['A_W1']; A_b1 = W['A_b1']
A_W2 = W['A_W2']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

# Compute max pre-activation for A layer1
def max_preact(row, bias):
    return np.sum(np.abs(row)) + bias
def min_preact(row, bias):
    return bias - np.sum(np.abs(row))

outgoing_norms = np.linalg.norm(A_W2, axis=0)  # for each layer1 unit, norm of column
zero_out = np.where(outgoing_norms < 1e-12)[0]
print("A layer1 units with zero outgoing norm:", len(zero_out))
print("Indices:", zero_out.tolist())

# Their kind
for i in zero_out:
    mx = max_preact(A_W1[i], A_b1[i])
    mn = min_preact(A_W1[i], A_b1[i])
    print(f"  unit {i}: min={mn:.4f}, max={mx:.4f}, kind={'0' if mx<=0 else '1' if mn>=0 else '2'}")
