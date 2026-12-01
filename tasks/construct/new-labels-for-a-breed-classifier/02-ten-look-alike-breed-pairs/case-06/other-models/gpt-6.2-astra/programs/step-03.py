# WHY: Inspect pair contrasts, hidden-weight correlations, and feature sign patterns using only weights.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
A=W['fc2_w']; M=W['fc1_w']; b=W['fc2_b']; ac=A-A.mean(0)
p=[[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]]
for name,B in [('A centered',ac),('fc2 x fc1',ac@M),('fc2 x centered fc1',ac@(M-M.mean(1,keepdims=True)))]:
    K=B@B.T
    R=K/np.sqrt(K.diagonal()[:,None]*K.diagonal()[None,:])
    print(name, 'r, sqrt norm^2',np.array([(R[i,j],K[i,i]**.5,K[j,j]**.5) for i,j in p]))
    if 'centered fc1' in name: print('correlation',R)
q=list(range(0,101,10))
print('fc2 quantiles',np.percentile(A,q),'centered',np.percentile(ac,q))
print('skew of fc2 (by column)')
print(np.percentile((ac**3).mean(0)/ac.std(0)**3,q))
print('fc1 row sum', np.percentile(M.sum(1),q))
print('correlation matrix(fc1 row sum, std, b, fc2 col sum, std, max, min, pos norm, neg norm, attn alignment)')
X=np.array([M.sum(1), M.std(1), W['fc1_b'],A.sum(0),A.std(0),A.max(0), A.min(0), np.linalg.norm(A.clip(0),axis=0),np.linalg.norm((-A).clip(0),axis=0), M@W['attn_q']])
print(np.corrcoef(X))
print('examples of fc2 col sorted',np.sort(A.T[:10]))
print('row fc2 means, skew',A.mean(1),((ac-ac.mean(1,keepdims=True))**3).mean(1)/ac.std(1)**3)
