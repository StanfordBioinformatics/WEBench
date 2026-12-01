# WHY: Analyze composed weight matrices and possible compression metrics only.
import numpy as np
w=np.load('/work/source_weights.npz')
W1,W2,W3=[w[k] for k in ('W1','W2','W3')]
L=W3-W3.mean(axis=0,keepdims=True)
G=W1@W1.T
for name,T in [('centered W3',L),('L W2',L@W2),
               ('W2 W1',W2@W1),('L W2 W1',L@W2@W1),
               ('L W2 G',L@W2@G)]:
    s=np.linalg.svd(T,compute_uv=False)
    print(name, np.round(s[:16],5), "tail energy", np.sum(s[8:]**2)/np.sum(s*s))
print('W1 row norm quantiles',np.quantile(np.linalg.norm(W1,axis=1),[0,.1,.5,.9,1]))
print('W2 column-sum shift norm',np.linalg.norm(W2@(np.ones(128)+w['b1'])))
print('centered output row squared norms',np.sum(L*L,axis=1))
print('output metric diagonal range',np.min(np.sum(L*L,axis=0)),np.max(np.sum(L*L,axis=0)))
print('G eig quantiles',np.quantile(np.linalg.eigvalsh(G),[0,.1,.5,.9,1]))
# Spatial smoothness statistics of the weight filters (not images or inputs).
F=W1.reshape(128,28,28)
print('filter energy',np.sum(F**2),
      'horizontal difference energy',np.sum(np.diff(F,axis=2)**2),
      'vertical difference energy',np.sum(np.diff(F,axis=1)**2))
