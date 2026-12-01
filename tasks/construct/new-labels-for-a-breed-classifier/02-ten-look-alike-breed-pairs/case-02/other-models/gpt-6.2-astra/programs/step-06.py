# WHY: Examine row log-partitions and how raw within-pair contrasts align with contrasts smoothed by the fc1 weight Gram matrix.
import numpy as np
from scipy.special import logsumexp
np.set_printoptions(linewidth=150,precision=4,suppress=True)
a=W['fc2_w']; S=W['fc1_w']; ac=a-a.mean(0)
p=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
print('std across rows of mean coefficient', ac.mean(1).std())
for T in [.025,.035,.045,.055,.065,.075,.085,.095,.12,.15,.25]:
    lpart=lambda x:T*(logsumexp(x/T,axis=1)-np.log(x.shape[1]))
    k=lpart(ac)
    print('T',T,'log partition std: centered, raw, unit-weighted',
          k.std(), lpart(a).std(), lpart(ac+T*np.log(np.linalg.norm(S,axis=1))).std(),
          'cor with row l2',np.corrcoef(k,np.linalg.norm(ac,axis=1))[0,1])
R=S/np.linalg.norm(S,axis=1,keepdims=True)
d=(ac[p[:,0]]-ac[p[:,1]])/2
dr=d@(R@R.T)
v=lambda x,y: [np.corrcoef(q,t)[0,1] for q,t in zip(x,y)]
print('d and d smoothed',np.array(v(d,dr)))
print('abs(d) vs smoothed abs alignment',np.array(v(abs(d),abs(dr))))
