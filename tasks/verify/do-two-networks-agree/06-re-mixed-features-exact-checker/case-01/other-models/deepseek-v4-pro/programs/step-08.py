# WHY: Compute exact interval bounds for layer 1 pre-activations to identify always active/dead neurons.
import numpy as np

A_W1 = W['A_W1']
A_b1 = W['A_b1']
B_W1 = W['B_W1']
B_b1 = W['B_b1']

def preact_bounds(W, b):
    # W: (n, 16), b: (n,)
    # min = b - sum(|W|, axis=1), max = b + sum(|W|, axis=1)
    abs_sum = np.sum(np.abs(W), axis=1)
    min_val = b - abs_sum
    max_val = b + abs_sum
    return min_val, max_val

A_min1, A_max1 = preact_bounds(A_W1, A_b1)
B_min1, B_max1 = preact_bounds(B_W1, B_b1)

print("A layer 1: always dead (max<=0):", np.sum(A_max1 <= 0))
print("A layer 1: always active (min>=0):", np.sum(A_min1 >= 0))
print("B layer 1: always dead:", np.sum(B_max1 <= 0))
print("B layer 1: always active:", np.sum(B_min1 >= 0))

# Also check how many have both signs
print("A layer 1: mixed:", np.sum((A_min1 < 0) & (A_max1 > 0)))
print("B layer 1: mixed:", np.sum((B_min1 < 0) & (B_max1 > 0)))
