# WHY: write the answer score matrix S (one-hot on the inferred unit->breed assignment; unique maximum matching) and verify uniqueness of the optimum by a second-best check.
import numpy as np, itertools
from scipy.optimize import linear_sum_assignment
assign = {0: 9, 1: 7, 2: 6, 3: 3, 4: 8, 5: 1, 6: 11, 7: 10, 8: 0, 9: 4, 10: 5, 11: 2}
ku = np.asarray(W['known_units']).astype(int)
for u in range(12):
    if ku[u] >= 0: assert assign[u] == ku[u], (u, ku[u])
assert sorted(assign.values()) == list(range(12))
S = np.zeros((12, 12), dtype=np.float64)
for u, j in assign.items(): S[u, j] = 10.0
r, c = linear_sum_assignment(-S)
print('matching', dict(zip(r.tolist(), c.tolist())), 'total', S[r, c].sum())
# second best: forbid each chosen edge in turn and re-solve
best2 = max((lambda S2: S2[linear_sum_assignment(-S2)].sum())(np.where((np.arange(12)[:, None] == u) & (np.arange(12)[None, :] == j), -1e5, S)) for u, j in assign.items())
print('best total 120, second-best total', best2)
np.savez('/work/answer.npz', S=S)
d = np.load('/work/answer.npz'); print(d['S'].shape, d['S'].dtype, np.isfinite(d['S']).all(), np.abs(d['S']).max())
names = ['American Bulldog', 'American Pit Bull Terrier', 'Beagle', 'Birman', 'English Setter', 'Havanese', 'Pomeranian', 'Ragdoll', 'Saint Bernard', 'Shiba Inu', 'Siamese', 'Wheaten Terrier']
for u in range(12): print(u, '->', assign[u], names[assign[u]])
