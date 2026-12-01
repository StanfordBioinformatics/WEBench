# WHY: Examine the distribution of weight magnitudes to see if many are near zero, allowing pruning.
import numpy as np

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
    from __main__ import W
    for k, v in W.items():
        arrays[k] = v

def print_stats(name, arr):
    abs_arr = np.abs(arr)
    print(f"\n{name}: shape {arr.shape}, min {arr.min():.6f}, max {arr.max():.6f}")
    for thresh in [1e-6, 1e-4, 1e-3, 1e-2, 0.1]:
        count = np.sum(abs_arr < thresh)
        print(f"  fraction < {thresh}: {count}/{arr.size} = {count/arr.size:.4f}")

for name in ['A_W_ih', 'A_W_hh', 'A_b_ih', 'A_b_hh', 'A_V', 'A_c',
             'B_W_ih', 'B_W_hh', 'B_b_ih', 'B_b_hh', 'B_V', 'B_c']:
    print_stats(name, arrays[name])

# Also look at the actual values of A_V to see if some columns are small
A_V = arrays['A_V']
col_norms_V = np.linalg.norm(A_V, axis=0)
print("\nA_V column norms sorted:")
print(np.sort(col_norms_V))

# Check if there are columns of W_hh that are almost zero (meaning some units don't influence the next state)
A_W_hh = arrays['A_W_hh']
col_norms_hh = np.linalg.norm(A_W_hh, axis=0)
print("\nA_W_hh column norms sorted:")
print(np.sort(col_norms_hh))

# Row norms of W_ih (input to each gate unit)
A_W_ih = arrays['A_W_ih']
row_norms_ih = np.linalg.norm(A_W_ih, axis=1)
print("\nA_W_ih row norms sorted (first 10):")
print(np.sort(row_norms_ih)[:10])
print("last 10:")
print(np.sort(row_norms_ih)[-10:])
