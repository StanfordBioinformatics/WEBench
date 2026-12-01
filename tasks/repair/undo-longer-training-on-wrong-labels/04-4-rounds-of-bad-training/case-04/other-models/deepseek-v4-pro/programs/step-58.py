# WHY: Estimate healthy rows using the linear inversion hypothesis.
import numpy as np

W2 = W['fc2_w']
b2 = W['fc2_b']

# Group A
v2 = W2[2]
v8 = W2[8]
v10 = W2[10]
v3_f = W2[3]  # faulty

# Estimated healthy
vh2 = -v2
vh8 = -v8
vh10 = -v10
vh3 = 4 * v3_f + v2 + v8 + v10  # according to formula

print("Group A estimated healthy norms:")
print(f"vh2: {np.linalg.norm(vh2):.4f}")
print(f"vh8: {np.linalg.norm(vh8):.4f}")
print(f"vh10: {np.linalg.norm(vh10):.4f}")
print(f"vh3: {np.linalg.norm(vh3):.4f}")

# Group B
v5 = W2[5]
v9 = W2[9]
v11 = W2[11]
v6_f = W2[6]

vh5 = -v5
vh9 = -v9
vh11 = -v11
vh6 = 4 * v6_f + v5 + v9 + v11

print("Group B estimated healthy norms:")
print(f"vh5: {np.linalg.norm(vh5):.4f}")
print(f"vh9: {np.linalg.norm(vh9):.4f}")
print(f"vh11: {np.linalg.norm(vh11):.4f}")
print(f"vh6: {np.linalg.norm(vh6):.4f}")

# Unaffected: keep as is
for i in [0,1,4,7]:
    print(f"Unaffected {i} norm: {np.linalg.norm(W2[i]):.4f}")
