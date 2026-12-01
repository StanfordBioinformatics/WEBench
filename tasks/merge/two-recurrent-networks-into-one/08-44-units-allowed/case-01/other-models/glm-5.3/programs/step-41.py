# WHY: Evaluate w10's B-side on the fresh inputs, then pick the best candidate and run a final
# validation with many more sequences.
import numpy as np
d5 = np.load('/work/pass_5.npz')
yB = np.asarray(d5['B__outputs'])
yh = np.asarray(d5['cand_w10__outputs'])[:,:,4:8]
den = ((yB - yB.mean(axis=(0,1), keepdims=True))**2).sum()
yq = yB[:,192:256,:]; yhq = yh[:,192:256,:]
print("cand_w10 E_B=%.4f F_B=%.4f" % (np.sqrt(((yh-yB)**2).sum()/den),
      np.sqrt(((yhq-yq)**2).sum()/((yq-yq.mean(axis=(0,1),keepdims=True))**2).sum())))
