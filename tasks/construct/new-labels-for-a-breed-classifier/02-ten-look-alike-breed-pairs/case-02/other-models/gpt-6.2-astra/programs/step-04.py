# WHY: Compare source-head common-mode coefficients to squared weight norms in different weight metrics.
import numpy as np
np.set_printoptions(linewidth=155,precision=3,suppress=True)
a=W['fc2_w']; a=a-a.mean(0); S=W['fc1_w']
a0=a-a.mean(1,keepdims=True)
pairs=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
cols=[a0,a0@S]
modes=[a.mean(1),a@np.linalg.norm(S,axis=1)/sum(np.linalg.norm(S,axis=1))]
# Weight units by incoming row sum rank as a possible common-mode direction
q=np.argsort(np.argsort(S.sum(1)))/127
modes.append(a@(0.5+q)/128)
for x in cols:
    v=(x**2).sum(1)
    d=x[pairs[:,0]]-x[pairs[:,1]]
    vd=(d**2).sum(1)/4
    print("v",v)
    for y in modes:
        slope=np.cov(v,y)[0,1]/np.var(v,ddof=1)
        print("cor, slope", np.corrcoef(y,v)[0,1], slope, "correction", -slope*vd)
print('common-mode coefs',modes)
print("cor of each fc2 row with S row sums",np.corrcoef(np.vstack((a,S.sum(1))))[-1,:20])
