# WHY: Compute E_A and F_A on 8 fresh sequences for cand_J2.
import numpy as np
d = np.load('/work/pass_10.npz')
yh = np.asarray(d['cand_J2__outputs'])[:,:,:4]
y = np.asarray(d['A__outputs'])
den = ((y - y.mean(axis=(0,1), keepdims=True))**2).sum()
yq = y[:,192:256,:]; yhq = yh[:,192:256,:]
denq = ((yq-yq.mean(axis=(0,1),keepdims=True))**2).sum()
print("E_A=%.4f F_A=%.4f" % (np.sqrt(((yh-y)**2).sum()/den), np.sqrt(((yhq-yq)**2).sum()/denq)))
