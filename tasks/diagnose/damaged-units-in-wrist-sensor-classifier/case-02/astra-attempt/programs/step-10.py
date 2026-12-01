# WHY: Compare weight-derived Gram matrices under smooth temporal metrics, enumerating three-row exclusions.
import numpy as np, itertools
from scipy.fft import dct
z=np.load('/work/source.npz'); A=z['W1']; B=z['W2']; C=z['W3']; D=z['W4']
Y=dct(A.reshape(12,2,48),norm='ortho',axis=-1)
P=((D-D.mean(axis=0))@C@B).T
G=P@P.T; G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
triplets=list(itertools.combinations(range(12),3))
pairs=[np.array([(i,j) for i in range(12) for j in range(i) if i not in bad and j not in bad]) for bad in triplets]
best=[]
for steps in [.03,.1,.3,1,3,10,30]:
    for decay in [.1,.3,1,3,10]:
        for power in [1,2]:
            w=1/(1+np.arange(48)*decay)**power
            X=(Y*np.sqrt(np.array([1,steps]))[None,:,None]*np.sqrt(w)[None,None,:]).reshape(12,96)
            K=X@X.T; K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
            scores=np.array([np.mean((K[p[:,0],p[:,1]]-G[p[:,0],p[:,1]])**2) for p in pairs])
            best.append((scores.min(),triplets[scores.argmin()],steps,decay,power))
print('best metrics/triples:')
for v in sorted(best)[:25]: print(v)
for steps,decay,power in [(1,1,2),(1,3,2),(.3,3,2),(3,3,2)]:
    w=1/(1+np.arange(48)*decay)**power
    X=(Y*np.sqrt(np.array([1,steps]))[None,:,None]*np.sqrt(w)[None,None,:]).reshape(12,96)
    K=X@X.T; K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
    err=(K-G)**2; np.fill_diagonal(err,0)
    print('metric',steps,decay,power,'row error',np.round(err.mean(axis=1),4))
    print('best subsets',sorted([(np.mean(err[p[:,0],p[:,1]]),bad) for bad,p in zip(triplets,pairs)])[:8])
np.savez('/work/gram_search.npz',best=np.array([[v[0],*v[1],*v[2:]] for v in sorted(best)]))
