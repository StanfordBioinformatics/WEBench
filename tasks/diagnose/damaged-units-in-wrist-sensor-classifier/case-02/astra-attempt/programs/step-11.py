# WHY: Test localization robustness across algebraic downstream weight features and temporal weight metrics.
import numpy as np, itertools
from scipy.fft import dct
z=np.load('/work/source.npz'); A=z['W1']; B=z['W2']; C=z['W3']; D=z['W4']
Dc=D-D.mean(axis=0)
norm=lambda x: x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
features={
 'B':B.T, 'CB':(C@B).T, 'DCB':(Dc@C@B).T,
 'DnormCB':(norm(Dc)@C@B).T,
 'DCnormB':(Dc@norm(C)@B).T,
 'DnormCnormB':(norm(Dc)@norm(C)@B).T,
 'D_Cpos_B':(Dc@np.maximum(C,0)@B).T,
 'D_Cneg_B':(Dc@np.minimum(C,0)@B).T,
 'Dpos_CB':(np.maximum(D,0)@C@B).T,
 'Dneg_CB':(np.minimum(D,0)@C@B).T,
 'CposB':(np.maximum(C,0)@B).T,
 'CnegB':(np.minimum(C,0)@B).T,
}
Y=dct(A.reshape(12,2,48),norm='ortho',axis=-1)
triplets=np.array(list(itertools.combinations(range(12),3)))
inds=[np.array([(i,j) for i in range(12) for j in range(i) if i not in bad and j not in bad]) for bad in triplets]
metrics=[]
for ratio in [.1,.3,1,3]:
    for decay,power in [(1,1),(3,1),(1,2),(3,2)]:
        w=1/(1+np.arange(48)*decay)**power
        X=(Y*np.sqrt([1,ratio])[None,:,None]*np.sqrt(w)).reshape(12,96)
        K=X@X.T; K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
        metrics.append((ratio,decay,power,K))
results=[]
for name,F in features.items():
    for shrink in [0,.1,.3]:
        G=F@F.T
        s,u=np.linalg.eigh(G)
        G=(u*np.maximum(s-shrink*s.max(),0))@u.T
        G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
        bests=[]
        for ratio,decay,power,K in metrics:
            err=(G-K)**2
            scores=np.array([err[p[:,0],p[:,1]].mean() for p in inds])
            bests.append((scores.min(),tuple(triplets[scores.argmin()]),ratio,decay,power))
        best=min(bests)
        results.append((name,shrink,best))
        print(name,shrink,best)
np.savez('/work/features.npz',**features)
np.savez('/work/gram_variants.npz',results=np.array(results,dtype=object))
