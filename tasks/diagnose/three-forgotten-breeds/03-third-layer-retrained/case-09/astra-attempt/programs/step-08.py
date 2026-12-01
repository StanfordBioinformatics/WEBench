# WHY: Examine class-aligned conv3 matrix energy and nonnegative weight decompositions.
import numpy as np, itertools
w=np.load('/work/weights.npz')
paths=np.load('/work/spatialpaths.npz')
triples=np.array(list(itertools.combinations(range(16),3)))
for key in ['uniform_0_0.5','uniform_0.1_0.5','center_0.1_0.5']:
    D=paths[key]; common=D.mean(0)
    D=D-common
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    B=np.stack([np.ones(96),common],1); Q=np.linalg.qr(B)[0]
    X=D.T-Q@(Q.T@D.T)
    X/=np.linalg.norm(X,axis=0,keepdims=True)
    C=w['conv3_w']
    mats={
        'dc':-.4*C.sum((2,3))-w['conv3_b'][:,None]/64,
        'full':-C.reshape(96,-1),
        'spatial_residual':(C-C.mean((2,3),keepdims=True)).reshape(96,-1)
    }
    print('\npath',key)
    for mkey,M in mats.items():
        M=M-Q@(Q.T@M)
        energy=np.linalg.norm(X.T@M,axis=1)**2
        print(mkey,'class energies',np.round(energy/energy.mean(),2))
        if mkey!='dc':continue
        A=X[:,triples].transpose(1,0,2)
        G=np.einsum('tni,tnj->tij',A,A)
        R=np.einsum('tni,nk->tik',A,M)
        for ridge in [.1,1.,10.]:
            # Enumerate the eight faces of each three-generator nonnegative cone.
            gains=np.zeros((len(triples),64))
            for active in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
                gg=G[:,active,:][:,:,active]+ridge*np.eye(len(active))[None]
                rr=R[:,active,:]
                coef=np.linalg.solve(gg,rr)
                good=np.min(coef,axis=1)>=0
                gain=np.sum(coef*rr,axis=1)
                gains=np.maximum(gains,np.where(good,gain,0))
            order=np.argsort(gains.sum(1))[::-1]
            print('nonnegative DC ridge',ridge,'top',
                  [(tuple(triples[k]),round(gains[k].sum()/np.sum(M*M),4)) for k in order[:6]])
