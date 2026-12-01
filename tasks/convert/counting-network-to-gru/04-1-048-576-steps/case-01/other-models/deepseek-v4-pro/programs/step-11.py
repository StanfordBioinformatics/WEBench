# WHY: Analyze source states from pass_2 to identify unit functions
import numpy as np

data = np.load('/work/pass_2.npz')
state = data['source__state']  # [16, 256, 48]
outputs = data['source__outputs']  # [16, 256, 4]

print("State shape:", state.shape)
print("Outputs shape:", outputs.shape)

# For each unit, compute min, max, and number of distinct values across all sequences and times
n_units = 48
for u in range(n_units):
    vals = state[:, :, u]
    unique = np.unique(vals)
    if len(unique) > 1:
        print(f"Unit {u}: min={vals.min():.6f}, max={vals.max():.6f}, unique count={len(unique)}", end="")
        if len(unique) <= 20:
            print(f", values={np.sort(unique)}")
        else:
            print()
    else:
        print(f"Unit {u}: constant {unique[0]}")

# Also check outputs range
print("\nOutput ranges per dimension:")
for j in range(4):
    print(f"  out {j}: min={outputs[:,:,j].min():.6f}, max={outputs[:,:,j].max():.6f}")

# Let's look at the first sequence's state over time for a few units that change
print("\nFirst sequence, first 20 steps, selected units:")
seq0 = state[0]
for t in range(20):
    print(f"  t={t}: {seq0[t, [3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47]]}")
