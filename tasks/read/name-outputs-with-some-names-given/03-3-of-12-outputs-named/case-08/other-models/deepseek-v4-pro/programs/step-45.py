# WHY: Compute breed score matrix from diagnostic input responses to assign units within groups.
import numpy as np

data = np.load('/work/pass_4.npz')
outputs = data['source__outputs']  # 16x12

breed_inputs = {
    0: [1, 13],  # Birman
    1: [11],     # British Shorthair (round)
    2: [4],      # Egyptian Mau
    3: [5, 15],  # GSP
    4: [6],      # Leonberger
    5: [8],      # Pomeranian
    6: [2],      # Ragdoll
    7: [12],     # Russian Blue
    8: [9],      # Shiba Inu
    9: [0, 14],  # Siamese
    10: [7],     # Staffie
    11: [10],    # Wheaten
}

S_diag = np.zeros((12, 12))
for breed, idxs in breed_inputs.items():
    mean_logits = outputs[idxs].mean(axis=0)  # (12,)
    S_diag[:, breed] = mean_logits

print("S_diag (unit x breed):")
print(np.round(S_diag, 3))

# Check known units
known = {0:0, 3:6, 5:3}
for u, j in known.items():
    best = np.argmax(S_diag[u])
    print(f"Unit {u} (true {j}): best breed {best} with score {S_diag[u,best]:.3f}, true breed score {S_diag[u,j]:.3f}")

# Hungarian assignment
from scipy.optimize import linear_sum_assignment
row_ind, col_ind = linear_sum_assignment(-S_diag)
print("\nHungarian assignment:")
for u, j in zip(row_ind, col_ind):
    print(f"Unit {u} -> breed {j}, score={S_diag[u,j]:.3f}")
