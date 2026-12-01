# WHY: Compute ideal biases from original biases using log-sum-exp.
import numpy as np
b = W['fc2_b']
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
print("Original b:", b)
print("Pair biases:")
for c, (i,j) in enumerate(pairs):
    sum_b = b[i] + b[j]
    ideal_b = np.log(np.exp(b[i]) + np.exp(b[j]))
    print(f"Class {c}: breeds {i},{j}, b_i={b[i]:.4f}, b_j={b[j]:.4f}, sum={sum_b:.4f}, ideal={ideal_b:.4f}, diff={ideal_b - sum_b:.4f}")
