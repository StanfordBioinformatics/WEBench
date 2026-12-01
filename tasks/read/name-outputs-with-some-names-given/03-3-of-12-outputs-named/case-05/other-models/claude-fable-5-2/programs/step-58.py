# WHY: write the answer. S[u, j] = 1 for the unit->breed reading reached from the probe experiments and weight analysis (named units included), plus 0.1 x the measured mean softmax of unit u on the breed-j probe designs (surveys 1+2). Verify that the maximum-total matching is this reading and that it is unique, then save /work/answer.npz.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=3, suppress=True, linewidth=220)
names = ['Abyssinian', 'Bengal', 'Great Pyrenees', 'Maine Coon', 'Miniature Pinscher', 'Newfoundland', 'Pomeranian', 'Pug', 'Samoyed', 'Scottish Terrier', 'Shiba Inu', 'Wheaten Terrier']
def sm(Z):
    P = np.exp(Z - Z.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)
Z1 = np.load('/work/s1_Z.npy'); Z2 = np.load('/work/s2_Z.npy')
PM = (sm(Z1).reshape(12, 8, 12).mean(1) + sm(Z2).reshape(12, 8, 12).mean(1)) / 2    # rows: breed design j (listed order), cols: unit u
final = {0: 3, 1: 10, 2: 2, 3: 8, 4: 5, 5: 7, 6: 0, 7: 6, 8: 11, 9: 1, 10: 4, 11: 9}   # unit -> listed breed index
known = np.asarray(W['known_units']).astype(int)
for u, j in enumerate(known):
    if j >= 0: assert final[u] == j, (u, j)
S = 0.1 * PM.T.astype(np.float64)
for u, j in final.items(): S[u, j] += 1.0
S = np.ascontiguousarray(S, dtype=np.float64)
r, c = linear_sum_assignment(-S)
best = S[r, c].sum()
print('matching:', {int(u): names[int(j)] for u, j in zip(r, c)}, 'total', round(float(best), 4))
assert all(final[int(u)] == int(j) for u, j in zip(r, c))
# uniqueness: forbid each chosen pair in turn; every alternative optimum must be strictly smaller
second = -np.inf
for u, j in zip(r, c):
    T = S.copy(); T[u, j] = -1e3
    rr, cc = linear_sum_assignment(-T)
    second = max(second, T[rr, cc].sum())
print('best', best, 'second best', second, 'gap', best - second)
assert best - second > 0.5
assert S.shape == (12, 12) and np.isfinite(S).all() and np.abs(S).max() <= 1e6
np.savez('/work/answer.npz', S=S)
chk = np.load('/work/answer.npz')
print(chk.files, chk['S'].shape, chk['S'].dtype)
print(S)
