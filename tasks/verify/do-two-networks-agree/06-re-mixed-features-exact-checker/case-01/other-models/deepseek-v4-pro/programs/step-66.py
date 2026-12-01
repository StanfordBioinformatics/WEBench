# WHY: Debug MILP infeasibility by checking a concrete point (x=0).
import numpy as np

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']

x = np.zeros(16)
z1 = x @ A_W1.T + A_b1
h1 = np.maximum(0, z1)
z2 = h1 @ A_W2.T + A_b2
h2 = np.maximum(0, z2)
z3 = h2 @ A_W3.T + A_b3
h3 = np.maximum(0, z3)

delta1 = (z1 > 0).astype(float)
delta2 = (z2 > 0).astype(float)
delta3 = (z3 > 0).astype(float)

# Check z1 = W1 x + b1: trivial
# Check h1 constraints
print("Checking layer 1 ReLU constraints...")
for j in range(256):
    if not (h1[j] >= z1[j] - 1e-9):
        print(f"  h1[{j}] >= z1[{j}] violated: {h1[j]} >= {z1[j]}")
    if delta1[j] == 1:
        # h1 should equal z1
        if abs(h1[j] - z1[j]) > 1e-9:
            print(f"  active unit {j}: h1={h1[j]}, z1={z1[j]}")
    else:
        # h1 should be 0 and z1 <= 0
        if h1[j] != 0:
            print(f"  inactive unit {j}: h1={h1[j]} (should be 0)")
        if z1[j] > 1e-9:
            print(f"  inactive unit {j}: z1={z1[j]} (should be <=0)")

# Now check the MILP big-M constraints for layer 1
M1 = np.maximum(np.maximum(0, z1), -np.minimum(0, z1)) + 1.0  # not exactly the ones we used, but close
# Actually we used M1 = max(z1_high, -z1_low)+1, which is larger than needed.
# For this specific point, the constraints should hold with the M1 we defined earlier.
# Let's compute the M1 we used:
abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1
M1_used = np.maximum(z1_high, -z1_low) + 1.0

for j in range(256):
    # h1 <= z1 + M1*(1-delta)
    if delta1[j] == 0:
        rhs = z1[j] + M1_used[j] * 1
        if h1[j] > rhs + 1e-9:
            print(f"  inactive {j}: h1={h1[j]} > z1+M1={rhs}")
    else:
        rhs = z1[j] + 0
        if abs(h1[j] - rhs) > 1e-9:
            print(f"  active {j}: h1={h1[j]} != z1={z1[j]}")
    # h1 <= M1 * delta
    if h1[j] > M1_used[j] * delta1[j] + 1e-9:
        print(f"  {j}: h1={h1[j]} > M1*delta={M1_used[j]*delta1[j]}")
print("Done.")
