# WHY: Build the score matrix S from the final assignment and verify with the
# Hungarian algorithm that the max-total matching is unique and equals the assignment.
import numpy as np
from scipy.optimize import linear_sum_assignment
assign = {0:3, 1:10, 2:2, 3:8, 4:5, 5:7, 6:0, 7:6, 8:11, 9:1, 10:4, 11:9}
names = ["Abyssinian","Bengal","Great Pyrenees","Maine Coon","Miniature Pinscher",
         "Newfoundland","Pomeranian","Pug","Samoyed","Scottish Terrier","Shiba Inu","Wheaten Terrier"]
S = np.full((12,12), -100.0)
for u,j in assign.items(): S[u,j] = 1000.0
r,c = linear_sum_assignment(-S)
match = {int(a):int(b) for a,b in zip(r,c)}
print("hungarian:", match)
print("matches assignment:", match==assign)
# tie check: second-best matching total must be strictly lower
best = S[r,c].sum()
S2 = S.copy()
S2[r,c] = -1e6
r2,c2 = linear_sum_assignment(-S2)
print("best total:", best, "second best:", S2[r2,c2].sum(), "gap:", best-S2[r2,c2].sum())
print("known units ok:", match[7]==6, match[8]==11, match[11]==9)
np.savez('/work/answer.npz', S=S.astype(np.float64))
d = np.load('/work/answer.npz')
print("saved:", d.files, d['S'].shape, d['S'].dtype, float(np.abs(d['S']).max()))
for u in range(12): print(u, names[assign[u]])
