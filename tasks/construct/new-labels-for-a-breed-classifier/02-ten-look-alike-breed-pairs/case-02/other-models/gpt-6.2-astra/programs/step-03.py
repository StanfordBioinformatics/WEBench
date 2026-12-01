# WHY: Characterize learned feature and readout directions using only the incoming and outgoing weight matrices.
import numpy as np
np.set_printoptions(linewidth=160,precision=3,suppress=True)
A=W['fc2_w']; S=W['fc1_w']
pairs=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
print('A row quantiles:')
print(np.quantile(A,[.02,.10,.25,.5,.75,.9,.98],axis=1).T)
print('A col means quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('S row sum quantiles',np.quantile(S.sum(1),[0,.1,.25,.5,.75,.9,1]))
print('S col sum quantiles',np.quantile(S.sum(0),[0,.1,.25,.5,.75,.9,1]))
print('S svals',np.linalg.svd(S,compute_uv=False)[:40])
ac=A-A.mean(0)
def cor(v,w): return np.corrcoef(v,w)[0,1]
R=S/np.linalg.norm(S,axis=1,keepdims=True)
At=ac.T/np.linalg.norm(ac.T,axis=1,keepdims=True)
mask=np.triu(np.ones((128,128),dtype=bool),k=1)
print('cos correlation incoming to outgoing',cor((R@R.T)[mask],(At@At.T)[mask]))
print('incoming sums and norms vs outgoing means, stds, mins, maxs')
print(np.corrcoef(np.vstack([S.sum(1),np.linalg.norm(S,axis=1),A.mean(0),A.std(0),A.min(0),A.max(0)])))
C=ac@S
N=C/np.linalg.norm(C,axis=1,keepdims=True)
print('cos of row products for breed pairs', (N@N.T)[tuple(pairs.T)])
print('cos of row products full'); print(N@N.T)
print('A row product sums', C.sum(1))
print('source inter-breed difference relative to remaining head on each pair')
for i,j in pairs:
    d=(ac[i]-ac[j])/2
    print((i,j), np.linalg.norm(d), np.linalg.norm((ac[i]+ac[j])/2), abs(d).mean(), np.sqrt(np.mean(d**2)))
