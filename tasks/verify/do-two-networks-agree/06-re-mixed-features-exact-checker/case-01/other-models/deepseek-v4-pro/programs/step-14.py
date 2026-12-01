# WHY: Check if some layer-1 units have zero outgoing weights (i.e., not used in layer 2).
import numpy as np

A_W2 = W['A_W2']  # (256, 256) rows: layer 2 units, cols: layer 1 units
B_W2 = W['B_W2']

# For each layer-1 unit i, compute sum of absolute outgoing weights (column i of W2)
A_out = np.sum(np.abs(A_W2), axis=0)  # shape (256,)
B_out = np.sum(np.abs(B_W2), axis=0)

print("Number of A layer-1 units with zero outgoing weights:", np.sum(A_out == 0))
print("Number of B layer-1 units with zero outgoing weights:", np.sum(B_out == 0))

# Also check which kind these are
A_kinds = classify_units(W['A_W1'], W['A_b1'])
B_kinds = classify_units(W['B_W1'], W['B_b1'])
A_zero_out = np.where(A_out == 0)[0]
B_zero_out = np.where(B_out == 0)[0]
print("A zero-out units kinds:", [A_kinds[i] for i in A_zero_out])
print("B zero-out units kinds:", [B_kinds[i] for i in B_zero_out])
