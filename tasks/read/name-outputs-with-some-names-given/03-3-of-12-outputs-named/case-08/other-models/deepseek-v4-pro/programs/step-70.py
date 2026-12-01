# WHY: Analyze pass_6 outputs to create breed score matrix and check assignment.
import numpy as np

data = np.load('/work/pass_6.npz')
outputs = data['source__outputs']  # 16x12

# Breed mapping of inputs:
# 0: Siamese (9)
# 1: Birman (0)
# 2: Ragdoll (6)
# 3: British Shorthair (1)
# 4: Russian Blue (7)
# 5: Egyptian Mau (2)
# 6: Pomeranian (5)
# 7: Shiba Inu (8)
# 8: Wheaten Terrier (11)
# 9: GSP (3)
# 10: Leonberger (4)
# 11: Staffie (10)
# 12: Siamese variant (9)
# 13: Birman variant (0)
# 14: Shiba variant (8)
# 15: Wheaten variant (11)

breed_indices = {
    0: [1, 13],
    1: [3],
    2: [5],
    3: [9],
    4: [10],
    5: [6],
    6: [2],
    7: [4],
    8: [7, 14],
    9: [0, 12],
    10: [11],
    11: [8, 15]
}

S = np.zeros((12, 12))
for breed, idxs in breed_indices.items():
    S[:, breed] = outputs[idxs].mean(axis=0)

print("S matrix (unit x breed):")
print(np.round(S, 2))

# Check known units
known = {0:0, 3:6, 5:3}
for u, j in known.items():
    best = np.argmax(S[u])
    print(f"Unit {u} (true {j}): best breed {best} with {S[u,best]:.2f}, true breed score {S[u,j]:.2f}")

# Hungarian
from scipy.optimize import linear_sum_assignment
row_ind, col_ind = linear_sum_assignment(-S)
print("\nHungarian assignment:")
for u, j in zip(row_ind, col_ind):
    print(f"Unit {u} -> breed {j}, score={S[u,j]:.2f}")
