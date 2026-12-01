# WHY: Check availability and shapes of source arrays, and do initial inspection.
import numpy as np
import sys

# Try to find the arrays
arrays = {}
for prefix in ['A_', 'B_']:
    for suffix in ['W_ih', 'W_hh', 'b_ih', 'b_hh', 'V', 'c']:
        name = prefix + suffix
        try:
            arr = eval(name)
            arrays[name] = arr
        except NameError:
            pass

if not arrays:
    # Maybe they are in a dict W
    try:
        from __main__ import W
        for k, v in W.items():
            arrays[k] = v
    except:
        pass

if not arrays:
    print("Arrays not found in namespace. Trying to load from /work/")
    import os
    for f in os.listdir('/work'):
        if f.endswith('.npz'):
            data = np.load('/work/' + f)
            for k in data.files:
                arrays[k] = data[k]
            break

print("Loaded arrays:", list(arrays.keys()))
for k, v in arrays.items():
    print(f"{k}: shape {v.shape}, dtype {v.dtype}")

# Now we have the arrays; let's do some analysis
A_W_ih = arrays['A_W_ih']
A_W_hh = arrays['A_W_hh']
A_b_ih = arrays['A_b_ih']
A_b_hh = arrays['A_b_hh']
A_V = arrays['A_V']
A_c = arrays['A_c']
B_W_ih = arrays['B_W_ih']
B_W_hh = arrays['B_W_hh']
B_b_ih = arrays['B_b_ih']
B_b_hh = arrays['B_b_hh']
B_V = arrays['B_V']
B_c = arrays['B_c']

# Check ranks of W_hh
U, s, Vt = np.linalg.svd(A_W_hh, full_matrices=False)
print("\nA_W_hh singular values:", s[:10], "... sum:", np.sum(s))
print("Effective rank (tol 1e-5):", np.sum(s > 1e-5))

U, s, Vt = np.linalg.svd(B_W_hh, full_matrices=False)
print("B_W_hh singular values:", s[:10], "... sum:", np.sum(s))
print("Effective rank:", np.sum(s > 1e-5))

# Compare A and B weights
print("\nFrobenius norm of A_W_ih:", np.linalg.norm(A_W_ih))
print("Frobenius norm of B_W_ih:", np.linalg.norm(B_W_ih))
print("Difference A_W_ih - B_W_ih norm:", np.linalg.norm(A_W_ih - B_W_ih))

# Check if V matrices are low rank
U, s, Vt = np.linalg.svd(A_V, full_matrices=False)
print("A_V singular values:", s)
U, s, Vt = np.linalg.svd(B_V, full_matrices=False)
print("B_V singular values:", s)

# Look at biases
print("\nA_b_ih range:", np.min(A_b_ih), np.max(A_b_ih))
print("B_b_ih range:", np.min(B_b_ih), np.max(B_b_ih))
