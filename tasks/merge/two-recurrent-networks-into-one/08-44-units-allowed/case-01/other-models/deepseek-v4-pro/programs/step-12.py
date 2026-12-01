# WHY: Analyze zero rows in W_ih and W_hh, and understand the sparsity structure.
import numpy as np

# Load arrays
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

def analyze_sparsity(name, W_ih, W_hh):
    print(f"\n=== {name} ===")
    # Count zero rows in W_ih (192 rows)
    zero_rows_ih = np.where(np.all(W_ih == 0, axis=1))[0]
    print(f"Number of all-zero rows in W_ih: {len(zero_rows_ih)}")
    print(f"Indices: {zero_rows_ih}")
    # These indices correspond to specific gate and unit: idx < 64 -> r gate unit idx; 64-127 -> z gate unit idx-64; 128-191 -> n gate unit idx-128.
    # Let's see which units have zero rows for all three gates?
    zero_r = np.all(W_ih[:64] == 0, axis=1)  # shape (64,)
    zero_z = np.all(W_ih[64:128] == 0, axis=1)
    zero_n = np.all(W_ih[128:192] == 0, axis=1)
    units_all_zero_ih = np.where(zero_r & zero_z & zero_n)[0]
    print(f"Units with all three gate input rows zero: {units_all_zero_ih}")
    
    # For W_hh, count zero columns (each column corresponds to a unit's outgoing weights to all gates)
    zero_cols_hh = np.where(np.all(W_hh == 0, axis=0))[0]
    print(f"Number of all-zero columns in W_hh: {len(zero_cols_hh)}")
    print(f"Indices: {zero_cols_hh}")
    # Zero rows in W_hh?
    zero_rows_hh = np.where(np.all(W_hh == 0, axis=1))[0]
    print(f"Number of all-zero rows in W_hh: {len(zero_rows_hh)}")
    print(f"Indices: {zero_rows_hh}")
    
    # Also check: for each unit, is its recurrent influence from other units zero? That is, sum of absolute weights from all other units.
    # But more directly: if a column of W_hh is zero, that unit has no recurrent influence on any other unit's gates.
    # If a row of W_hh is zero, that gate for that unit receives no recurrent input.
    # Let's see which units have all three gate recurrent rows zero.
    zero_hr = np.all(W_hh[:64] == 0, axis=1)
    zero_hz = np.all(W_hh[64:128] == 0, axis=1)
    zero_hn = np.all(W_hh[128:192] == 0, axis=1)
    units_all_zero_hh_in = np.where(zero_hr & zero_hz & zero_hn)[0]
    print(f"Units with all three gate recurrent rows zero (no recurrent input): {units_all_zero_hh_in}")
    
    # Units that have no outgoing recurrent influence (all columns for that unit are zero)?
    units_zero_out = np.where(np.all(W_hh == 0, axis=0))[0]
    print(f"Units with all recurrent columns zero (no influence on others): {units_zero_out}")
    
    return

analyze_sparsity("A", A_W_ih, A_W_hh)
analyze_sparsity("B", B_W_ih, B_W_hh)

# Also check the biases: are there biases that force a gate to be always 0 or 1?
# sigmoid saturates at about +/-10. If b_ih + b_hh is very negative, r_t ~ 0; very positive, r_t ~ 1.
# Let's look at the sum b_ih + b_hh for each gate, since the input and recurrent terms can be zero or small.
print("\nA gate bias sums (b_ih + b_hh) for r gate:")
sums_r = A_b_ih[:64] + A_b_hh[:64]
print("min:", sums_r.min(), "max:", sums_r.max(), "mean:", sums_r.mean())
print("Number with sum < -10:", np.sum(sums_r < -10))
print("Number with sum > 10:", np.sum(sums_r > 10))
print("For z gate:")
sums_z = A_b_ih[64:128] + A_b_hh[64:128]
print("min:", sums_z.min(), "max:", sums_z.max(), "mean:", sums_z.mean())
print("Number with sum < -10:", np.sum(sums_z < -10))
print("Number with sum > 10:", np.sum(sums_z > 10))
print("For n gate:")
sums_n = A_b_ih[128:192] + A_b_hh[128:192]
print("min:", sums_n.min(), "max:", sums_n.max(), "mean:", sums_n.mean())
