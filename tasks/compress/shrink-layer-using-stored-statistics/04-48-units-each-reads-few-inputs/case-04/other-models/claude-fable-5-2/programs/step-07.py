# WHY: exact identity check of the candidate file using only EXECUTE results from pass 1: by design y' - be2 must equal P (y - be2) with P the projector onto the top-12 principal directions (P built from the submitted U and the weights); also look at how the source outputs split between the kept and dropped subspaces
import numpy as np
A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
g2, be2, v2 = A['g2'], A['be2'], A['v2']
D = g2 / np.sqrt(v2)
ans = np.load('/work/answer.npz')
Er = D[:, None] * ans['U']
print("E_r orthonormal:", np.abs(Er.T @ Er - np.eye(12)).max())
Pm = Er @ Er.T
P = np.load('/work/pass_1.npz')
ys, ya = P['source__outputs'], P['answer__outputs']
res = (ya - be2) - (ys - be2) @ Pm
print("max |(y'-be2) - P(y-be2)| over pass 1:", np.abs(res).max())
kept = (((ys - be2) @ Pm) ** 2).sum(1); tot = ((ys - be2) ** 2).sum(1)
print("per-input dropped fraction:", np.round(1 - kept / tot, 4))
print("per-input total ||y-be2||^2:", np.round(tot, 2), " population mean:", (g2 ** 2).sum())
