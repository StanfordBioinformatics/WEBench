# WHY: Evaluate candidates w00 and w05 against B on the fresh inputs (E_B, F_B), and also compare
# all candidates' B-side using the A-pass outputs of w10/w30/w70 (outputs 4-7 of those candidates
# can be compared with B only if B outputs are available; here we use pass_4's B outputs).
import numpy as np
d4 = np.load('/work/pass_4.npz')
d3 = np.load('/work/pass_3.npz')
yB = np.asarray(d4['B__outputs'])
den = ((yB - yB.mean(axis=(0,1), keepdims=True))**2).sum()
yq = yB[:,192:256,:]; denq = ((yq-yq.mean(axis=(0,1),keepdims=True))**2).sum()
for cand, src in [('cand_w00', 'cand_w00__outputs'), ('cand_w05','cand_w05__outputs')]:
    yh = np.asarray(d4[src])[:,:,4:8]
    num=((yh-yB)**2).sum(); yhq=yh[:,192:256,:]; numq=((yhq-yq)**2).sum()
    print(cand, "E_B=%.4f F_B=%.4f" % (np.sqrt(num/den), np.sqrt(numq/denq)))
# B-side for w10, w30, w70 from pass_3 (B outputs not in pass_3, so just report their A-side already computed)
print("A-side from pass_3: w10 E_A=0.0381, w30 E_A=0.0430, w70 E_A=0.0467")
