# WHY: Evaluate the three candidates against A on the fresh inputs (B comparison will follow);
# compute E_A and F_A for each to see which gate weighting gives the best A-side margin.
import numpy as np
d = np.load('/work/pass_3.npz')
yA = np.asarray(d['A__outputs'])
for cand in ['cand_w10__outputs','cand_w30__outputs','cand_w70__outputs']:
    yh = np.asarray(d[cand])[:,:,:4]
    num = ((yh-yA)**2).sum()
    den = ((yA - yA.mean(axis=(0,1), keepdims=True))**2).sum()
    yq = yA[:, 192:256, :]; yhq = yh[:, 192:256, :]
    numq = ((yhq-yq)**2).sum(); denq = ((yq - yq.mean(axis=(0,1),keepdims=True))**2).sum()
    print(cand, "E_A=%.4f F_A=%.4f" % (np.sqrt(num/den), np.sqrt(numq/denq)))
