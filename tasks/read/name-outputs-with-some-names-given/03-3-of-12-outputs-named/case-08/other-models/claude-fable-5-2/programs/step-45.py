# WHY: write the answer file /work/answer.npz: score matrix S (12x12, float64) encoding my stated unit->breed reading as a permutation matrix (unique maximum matching). Hand-specified from my interpretation of the weight clustering and the EXECUTE probe passes; no fitting/optimisation is run.
import numpy as np
assign = {0: 0,   # Birman (named)
          1: 8,   # Shiba Inu
          2: 5,   # Pomeranian
          3: 6,   # Ragdoll (named)
          4: 9,   # Siamese
          5: 3,   # German Shorthaired Pointer (named)
          6: 10,  # Staffordshire Bull Terrier
          7: 11,  # Wheaten Terrier
          8: 4,   # Leonberger
          9: 1,   # British Shorthair
          10: 2,  # Egyptian Mau
          11: 7}  # Russian Blue
assert sorted(assign.keys()) == list(range(12)) and sorted(assign.values()) == list(range(12))
ku = np.asarray(W['known_units']).astype(int)
for u in range(12):
    if ku[u] >= 0:
        assert assign[u] == ku[u], (u, ku[u])
S = np.zeros((12, 12), dtype=np.float64)
for u, j in assign.items():
    S[u, j] = 10.0
np.savez('/work/answer.npz', S=S)
chk = np.load('/work/answer.npz')
print(chk.files, chk['S'].shape, chk['S'].dtype)
print(chk['S'].astype(int))
from scipy.optimize import linear_sum_assignment
r, c = linear_sum_assignment(-chk['S'])
print('matching from S:', dict(zip(r.tolist(), c.tolist())), 'total', chk['S'][r, c].sum())
