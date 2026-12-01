# WHY: Evaluate cand_Ta against B on fresh inputs (E_B, F_B); also cross-check the analytic
# prediction for this candidate.
import numpy as np
d = np.load('/work/pass_7.npz')
yB = np.asarray(d['B__outputs'])
yh = np.asarray(d['cand_Ta__outputs'])[:,:,4:8]
den = ((yB - yB.mean(axis=(0,1), keepdims=True))**2).sum()
yq = yB[:,192:256,:]; yhq = yh[:,192:256,:]
print("cand_Ta E_B=%.4f F_B=%.4f" % (np.sqrt(((yh-yB)**2).sum()/den),
      np.sqrt(((yhq-yq)**2).sum()/((yq-yq.mean(axis=(0,1),keepdims=True))**2).sum())))
