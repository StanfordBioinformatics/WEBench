# WHY: Compare conv3 parameter shifts with fixed weight-derived class directions under several algebraic path conventions.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
A=W['conv3_w'].reshape(96,-1);b=W['conv3_b'];n=np.linalg.norm(A,axis=1)
R=np.eye(96)+.5*D['C4']
maps={}
for head in ('signed','positive','top32'):
    H=F.copy()
    if head=='positive':H=np.maximum(H,0)
    if head=='top32':
        H=np.maximum(H,0)
        threshold=np.sort(H,axis=1)[:,-32,None]
        H=np.where(H>=threshold,H,0)
    for rule in ('signed','guided','positive_edges'):
        Q=H
        for M in (W['fc1_w'],D['C6'],D['C5']):
            if rule=='positive_edges':Q=Q@np.maximum(M,0)
            else:
                Q=Q@M
                if rule=='guided':Q=np.maximum(Q,0)
        Q=Q@(np.maximum(R,0) if rule=='positive_edges' else R)
        if rule=='guided':Q=np.maximum(Q,0)
        maps[head+'_'+rule]=Q
for name,P in maps.items():
    # Center channel preferences to remove a global all-channel shift.
    P=P/(np.sum(np.abs(P),axis=1,keepdims=True)+1e-12)
    P=P-P.mean(0)
    P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
    print('\n',name)
    for mu in (.25,.4,.6):
        v=(b+mu*A.sum(1))/n
        v-=v.mean()
        s=P@v
        print(mu,np.round(s,2),'lowest',np.argsort(s)[:5])
np.savez('/work/positive_paths.npz',**maps)
