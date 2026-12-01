# WHY: Use folded-bias compatibility equations to vary the weight-derived conv2 scale proxy.
import numpy as np, itertools
w=np.load('/work/weights.npz'); paths=np.load('/work/spatialpaths.npz')
A2=w['conv2_w'].sum((2,3)); b2=w['conv2_b']
D=paths['uniform_0.1_0.5']; common=D.mean(0)
D-=common
D/=np.linalg.norm(D,axis=1,keepdims=True)
Q=np.linalg.qr(np.stack([np.ones(96),common],1))[0]
X=D.T-Q@(Q.T@D.T)
X/=np.linalg.norm(X,axis=0,keepdims=True)
tris=np.array(list(itertools.combinations(range(16),3)))
AA=X[:,tris].transpose(1,0,2)
G=np.einsum('tni,tnj->tij',AA,AA)+.1*np.eye(3)[None]
C=w['conv3_w'].sum((2,3)); b3=w['conv3_b']
for ridge in [.01,.1,1.,10.]:
    # This solves a relation among fixed weights and biases, not measured activations.
    m=np.linalg.solve(A2.T@A2+ridge*np.eye(32),-A2.T@b2+ridge*np.full(32,.35))
    beta_proxy=b2+A2@m
    print('ridge',ridge,'compatibility-vector range',np.round([m.min(),m.mean(),m.max()],3),
          'bias residual std',round(beta_proxy.std(),3))
    for base in [.25,.3,.4]:
        scale=np.maximum(.05,base+.5*beta_proxy)
        t=-C@scale-b3
        t-=Q@(Q.T@t)
        R=np.einsum('tni,n->ti',AA,t)
        coef=np.linalg.solve(G,R[:,:,None])[:,:,0]
        score=(t@t)-np.sum(coef*R,axis=1)
        score[coef.min(1)<0]=np.inf
        order=np.argsort(score)[:3]
        print(' base',base,[(tuple(tris[k]),round(score[k]/(t@t),4)) for k in order])
