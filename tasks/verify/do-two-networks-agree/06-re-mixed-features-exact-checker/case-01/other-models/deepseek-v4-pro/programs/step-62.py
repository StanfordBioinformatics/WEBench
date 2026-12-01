# WHY: Debug MILP infeasibility by checking M values.
import numpy as np

A_W1 = W['A_W1']; A_b1 = W['A_b1']
abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1
M1 = np.maximum(0, z1_high) + 1.0
# Check if M1 >= -z1_low for all j
viol = np.where(M1 < -z1_low)[0]
print("Number of violations (M1 < -z1_low):", len(viol))
if len(viol) > 0:
    print("Examples:")
    for j in viol[:5]:
        print(f"  j={j}: z1_low={z1_low[j]}, z1_high={z1_high[j]}, M1={M1[j]}, -z1_low={-z1_low[j]}")
