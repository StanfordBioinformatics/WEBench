# WHY: analyze EXECUTE pass 1: compare the candidate's outputs with the source's outputs (both from EXECUTE) and form the relative squared error estimate; only comparisons of EXECUTE results, no network is run in code
import numpy as np
A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
g2, be2 = A['g2'], A['be2']
P = np.load('/work/pass_1.npz')
print(P.files)
ys, ya = P['source__outputs'], P['answer__outputs']
hs, ha = P['source__hidden'], P['answer__hidden']
print("hidden identical between source and candidate:", np.abs(hs - ha).max())
print("row 0 (x = mu): max|y'-y| = %.4g, ||y'-y||^2 = %.4g" % (np.abs(ya[0] - ys[0]).max(), ((ya[0] - ys[0]) ** 2).sum()))
num = ((ya - ys) ** 2).sum(1)
print("per-input ||y'-y||^2:", np.round(num, 3))
print("per-input ||y - be2||^2:", np.round(((ys - be2) ** 2).sum(1), 2))
tot_pop = (g2 ** 2).sum()
idx = np.arange(1, 8)     # the 7 random draws (row 0 is mu itself)
print("estimate with population denominator (7 draws): %.5f" % (num[idx].sum() / (len(idx) * tot_pop)))
print("estimate with sample denominator (7 draws): %.5f" % (num[idx].sum() / ((ys[idx] - ys[idx].mean(0)) ** 2).sum()))
print("fraction of hidden units active per input:", (hs > 0).mean(1))
