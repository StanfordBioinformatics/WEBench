# WHY: Solve affine centering relations between weight tensors and biases; these are not activations for any input.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load('/work/weights_copy.npz');T=np.load('/work/algebra1.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
b4=W['conv4_b'];b5=W['conv5_b']
for boundary in [False,True]:
    f=np.ones(7) if not boundary else 1-np.abs(np.arange(7)-3)/8
    M5=np.einsum('oik,k->oi',W['conv5_w'][:,:,0,:],f)
    K=np.zeros((96,96))
    f4=np.ones((3,3)) if not boundary else np.outer([7/8,1,7/8],[7/8,1,7/8])
    for g in range(4):
        K[g*24:g*24+24,g*24:g*24+24]=np.einsum('oiyx,yx->oi',W['conv4_w'][g*24:g*24+24],f4)
    X=np.stack([M5.sum(1),np.ones(128)],1)
    cf=np.linalg.lstsq(X,-b5,rcond=None)[0]
    print('\nBoundary',boundary,'conv5 common centering/intercept',cf)
    m0=cf[0]
    for lam in [.001,.01,.1,1.]:
        # Solve weights/biases with a common-center ridge prior and a free affine intercept.
        X=np.column_stack([M5,np.ones(128)])
        reg=np.diag(np.r_[np.full(96,np.sqrt(lam)),0.])
        Y=np.r_[-b5,np.r_[np.full(96,np.sqrt(lam)*m0),0.]]
        center=np.linalg.lstsq(np.vstack([X,reg]),Y,rcond=None)[0]
        m=center[:96]
        print('lambda',lam,'center stats',np.round([m.min(),m.max(),m.mean(),m.std()],3),
              'weight-bias residual',np.linalg.norm(X@center+b5))
        v=K@m
        # Remove a generic shift in input centering and an output affine offset.
        Z=np.stack([K.sum(1),np.ones(96)],1)
        res=b4+v-Z@np.linalg.lstsq(Z,b4+v,rcond=None)[0]
        print('conv4 residual norm',np.linalg.norm(res))
        for mode in ['signed','positive_head','positive_steps','positive_fc1']:
            E=T[mode];E/=np.linalg.norm(E,axis=1,keepdims=True)
            a=E@res
            print(mode,a,'lowest5',np.argsort(a)[:5])
