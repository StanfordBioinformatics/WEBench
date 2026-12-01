# WHY: Measure upstream weight spectra, head coupling and the geometry of within-pair versus between-pair directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=W['fc2_w']; A=W['fc1_w']; q=W['attn_q']; r,t=W['redirect'].astype(int).T
def describe(s):
    return np.percentile(s,[0,10,25,50,75,90,100]).round(3)
def cos(X):
    X=X/np.maximum(1e-20,np.linalg.norm(X,axis=1,keepdims=True))
    return X@X.T
def off(M):
    return M[~np.eye(len(M),dtype=bool)]
for i in range(1,7):
    M=W[f'conv{i}_w'].reshape(len(W[f'conv{i}_b']),-1)
    print('conv',i,'norms',describe(np.linalg.norm(M,axis=1)), 'bias', describe(W[f'conv{i}_b']))
print('attention q', describe(q), 'norm',np.linalg.norm(q))
print('fc1 svals', np.linalg.svd(A,compute_uv=False)[:40])
print('fc1 mean product per row',describe(A.sum(1)), 'per col',describe(A.sum(0)))
C=F-F.mean(0)
print('fc2 and fc1 norm, offset, positive and negative amount correlations')
stats=np.stack([A.sum(1),np.linalg.norm(A,axis=1),W['fc1_b'],F.mean(0),np.linalg.norm(C,axis=0),C.max(0),-C.min(0)])
print(np.corrcoef(stats))
print('cos fc1 rows off diag',describe(off(cos(A))))
print('cos fc2 cols off diag',describe(off(cos(C.T))))
print('correlation (cosines between row pairs fc1, col pairs fc2)',np.corrcoef(off(cos(A)),off(cos(C.T)))[0,1])
for name,M in [('fc2',C),('coupled',C@A),('fc2pos',C.clip(0))]:
    print(name,'row norms',np.linalg.norm(M,axis=1))
    print('paired cosines',cos(M)[t,r])
    print('pair difference norms',np.linalg.norm(M[t]-M[r],axis=1))
    print('pair average norms',np.linalg.norm((M[t]+M[r])/2,axis=1))
    H=(M[t]-M[r])/2; G=(M[t]+M[r])/2
    proj=H.T@np.linalg.pinv(H@H.T)@H
    print('frac pair mean norm retained by projection off differences',np.linalg.norm(G-G@proj,axis=1)/np.linalg.norm(G,axis=1))
