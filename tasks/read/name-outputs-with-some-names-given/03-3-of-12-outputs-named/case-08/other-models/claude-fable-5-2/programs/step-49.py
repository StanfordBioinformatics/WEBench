# WHY: rewrite /work/answer.npz with the revised hand-specified reading (dog trio changed to unit1=Pomeranian, unit2=Wheaten, unit7=Shiba after the weights-only coat-type analysis and the full-frame fur probe). Permutation score matrix; no fitting/optimisation is run.
import numpy as np
assign = {0: 0,   # Birman (named)
          1: 5,   # Pomeranian
          2: 11,  # Wheaten Terrier
          3: 6,   # Ragdoll (named)
          4: 9,   # Siamese
          5: 3,   # German Shorthaired Pointer (named)
          6: 10,  # Staffordshire Bull Terrier
          7: 8,   # Shiba Inu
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
print(chk.files, chk['S'].shape, chk['S'].dtype, np.argmax(chk['S'], axis=1).tolist())
