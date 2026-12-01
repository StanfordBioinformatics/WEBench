# WHY: Compare several stated weight-only class-direction constructions against conv5's bias/sum discrepancy.
import numpy as np
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
A=z['fc2_w']-z['fc2_w'].mean(0)
B=z['fc1_w']; C=a['C']; V=a['V']; b=a['b']; s=a['s']
def pos(x): return np.maximum(x,0)
directions={}
for head in ['raw','pos','top','soft']:
    if head=='raw': H=A
    elif head=='pos': H=pos(A)
    elif head=='top': H=A*(A>np.quantile(A,.75,axis=1,keepdims=True))
    else: H=A/(1+np.exp(-A/.04))
    for f1 in ['raw','pos']:
        T=H@(B if f1=='raw' else pos(B))
        for g6 in ['raw','pos','soft']:
            if g6=='raw': U=T
            elif g6=='pos': U=pos(T)
            else: U=T/(1+np.exp(-T/(np.std(T,axis=1,keepdims=True)+1e-9)))
            d=U@C
            for g5 in ['raw','pos']:
                e=d if g5=='raw' else pos(d)
                e=e-e.mean(0)
                directions[head+'_'+f1+'_'+g6+'_'+g5]=e
r=b+.65*s
for key,d in directions.items():
    dn=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    score=dn@r
    print(key, 'lowest',np.argsort(score)[:5].tolist(), 'scores',np.round(score,2))
np.savez('/work/more_directions.npz',**directions)
