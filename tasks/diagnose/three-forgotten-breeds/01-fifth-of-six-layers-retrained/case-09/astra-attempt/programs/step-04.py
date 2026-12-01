# WHY: Analyze bias/kernel-sum consistency by regularized least squares between weight tensors only.
import numpy as np
w=np.load('/work/weights.npz')
F=w['fc2_w']; F-=F.mean(0)
C=F@w['fc1_w']; S6=w['conv6_w'].sum((2,3))
S5=w['conv5_w'].sum((2,3)); b5=w['conv5_b']
D=C@S6; D/=np.linalg.norm(D,axis=1,keepdims=True)
print('Bias versus total kernel sum correlations:')
for l in range(1,7):
    s=w[f'conv{l}_w'].sum((1,2,3)); b=w[f'conv{l}_b']
    print(l, 'corr',np.corrcoef(s,b)[0,1],
          'slope/intercept', np.linalg.lstsq(np.stack([s,np.ones(len(s))],1),b,rcond=None)[0],
          'residual sd',np.std(b-np.polyval(np.polyfit(s,b,1),s)))
# Residual orthogonal to a shared input-channel mean with a range of regularization strengths.
for m in [.15,.25,.35,.45,.55]:
    r0=b5+S5@np.full(96,m)
    print('\nprior',m)
    for lam in [.1,1,10,100,1e6]:
        delta=np.linalg.solve(S5.T@S5+lam*np.eye(96),-S5.T@r0)
        residual=r0+S5@delta
        score=D@residual
        print('lambda',lam,'mu range',np.round([m+delta.min(),m+delta.max()],3),
              'scores',np.round(score,3),'lowest',np.argsort(score)[:5])
