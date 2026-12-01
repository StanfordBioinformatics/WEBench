# WHY: Summarize authorized EXECUTE results and inspect frozen-head parameter statistics; no behavior is fitted.
import numpy as np
from scipy.special import softmax
W=dict(np.load('/work/weights.npz'))
groups={'textures':range(1,5),'portraits':range(5,14),'bodies':range(14,18)}
for name,ps in groups.items():
    Z=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in ps])
    prob=softmax(Z,axis=1)
    margins=Z-np.max(Z[:,:,None]-np.eye(16)[None]*1e6,axis=1)
    print('\n',name,'n',len(Z))
    print('wins',np.bincount(Z.argmax(1),minlength=16))
    print('mean probability',np.round(prob.mean(0),3))
    print('max probability',np.round(prob.max(0),3))
    print('logit std',np.round(Z.std(0),2))
    print('centered logit mean',np.round((Z-Z.mean(1,keepdims=True)).mean(0),2))
F=W['fc2_w']
print('\nFrozen head')
print('fc2 row sums',np.round(F.sum(1),3))
print('fc2 positive row sums',np.round(np.maximum(F,0).sum(1),3))
print('fc2 row norms',np.round(np.linalg.norm(F,axis=1),3))
M=(F-F.mean(0))@W['fc1_w']
print('fc2*fc1 row sums',np.round(M.sum(1),3))
print('fc2*fc1 row norms',np.round(np.linalg.norm(M,axis=1),3))
print('head signed bias products',np.round((F-F.mean(0))@W['fc1_b']+W['fc2_b'],3))
