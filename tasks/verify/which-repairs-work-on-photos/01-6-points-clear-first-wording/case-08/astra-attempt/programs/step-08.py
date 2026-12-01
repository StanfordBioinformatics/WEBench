# WHY: Measure class-row weight statistics and isolate known damage terms, without evaluating any network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
Z=np.load('/work/heads.npz')
A,B,D1,D2,H1,H2=[Z[k] for k in ['A','B','D1','D2','H1','H2']]
for j in [-1,1,2,4,5,8,9]:
    C=B if j<0 else H2[j]
    R=C[:,:-1]-C[:,:-1].mean(0)
    print('\nhead',j)
    print('centered class row weight sums',R.sum(1))
    print('centered class row positive/negative norm ratio',
          np.linalg.norm(np.maximum(R,0),axis=1)/np.linalg.norm(np.minimum(R,0),axis=1))
    print('centered class row norms',np.linalg.norm(R,axis=1))
    print('biases',C[:,-1])
print('\nBackbone weight scale summaries:')
for k in range(1,7):
    w=W[f'conv{k}_w']; b=W[f'conv{k}_b']
    n=np.linalg.norm(w.reshape(len(b),-1),axis=1)
    print(k, 'filter norm min/median/max',np.quantile(n,[0,.5,1]),
          'bias min/median/max',np.quantile(b,[0,.5,1]))
print('attention norm',np.linalg.norm(W['attn_q']),'range',W['attn_q'].min(),W['attn_q'].max())
# Extract exact scalar row mixing in 9 relative to 2, ignoring the separately changed biases.
d=H2[2,8,:-1]-H2[2,11,:-1]
t=np.dot(H2[9,8,:-1]-H2[2,8,:-1],d)/np.dot(d,d)
print('\nCandidate 9 row-8 extrapolation coefficient',t)
print('residual',np.linalg.norm(H2[9,8,:-1]-H2[2,8,:-1]-t*d))
# The candidate-1 first-layer change is exactly a small mean-column removal.
T=A[:,:-1]@np.ones((128,128))/128
coef=np.vdot(T,D1[1,:,:-1])/np.vdot(T,T)
print('candidate1 first-layer mean-column coefficient',coef,
      'residual',np.linalg.norm(D1[1,:,:-1]-coef*T))
