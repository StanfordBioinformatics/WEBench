# WHY: Compute E_B and F_B on the 8 fresh sequences for cand_J2, then decide whether to submit
# this candidate as the final answer.
import numpy as np
d = np.load('/work/pass_11.npz')
yh = np.asarray(d['cand_J2__outputs'])[:,:,4:8]
y = np.asarray(d['B__outputs'])
den = ((y - y.mean(axis=(0,1), keepdims=True))**2).sum()
yq = y[:,192:256,:]; yhq = yh[:,192:256,:]
denq = ((yq-yq.mean(axis=(0,1),keepdims=True))**2).sum()
print("E_B=%.4f F_B=%.4f" % (np.sqrt(((yh-y)**2).sum()/den), np.sqrt(((yhq-yq)**2).sum()/denq)))
