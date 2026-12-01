# WHY: Write the final answer: one-hot score matrix encoding the derived assignment
# u0->Birman(0), u1->Pomeranian(5), u2->Wheaten(11), u3->Ragdoll(6), u4->Siamese(9),
# u5->GSP(3), u6->Staffy(10), u7->Shiba(8), u8->Leonberger(4), u9->BSH(1), u10->Mau(2),
# u11->RussianBlue(7). Known units respected. Unique max-total matching (12000 vs <=11000).
import numpy as np
from scipy.optimize import linear_sum_assignment

assign = {0:0, 1:5, 2:11, 3:6, 4:9, 5:3, 6:10, 7:8, 8:4, 9:1, 10:2, 11:7}
names = {0:'Birman',1:'British Shorthair',2:'Egyptian Mau',3:'German Shorthaired Pointer',
         4:'Leonberger',5:'Pomeranian',6:'Ragdoll',7:'Russian Blue',8:'Shiba Inu',
         9:'Siamese',10:'Staffordshire Bull Terrier',11:'Wheaten Terrier'}
S = np.zeros((12,12), dtype=np.float64)
for u,j in assign.items():
    S[u,j] = 1000.0

# verify known units
known = np.array(W['known_units'])
for u in range(12):
    if known[u] >= 0:
        assert assign[u]==int(known[u]), (u, assign[u], known[u])
print("known units respected: u0=Birman, u3=Ragdoll, u5=GSP")

# verify matching uniqueness
r,c = linear_sum_assignment(-S)
tot = S[r,c].sum()
print("Hungarian total:", tot, "matching:", [(int(u), names[int(j)]) for u,j in zip(r,c)])
# uniqueness: best alternative matching
S2 = S.copy()
S2[r,c] = -1e9  # block the identity
r2,c2 = linear_sum_assignment(-S2)
print("best alternative total:", S2[r2,c2].sum(), "(must be < 12000 and no tie)")
# check no ties: second best strictly less
assert S2[r2,c2].sum() < tot - 1

np.savez('/work/answer.npz', S=S)
print("saved /work/answer.npz", S.shape, S.dtype, "max|S|=", np.abs(S).max())
