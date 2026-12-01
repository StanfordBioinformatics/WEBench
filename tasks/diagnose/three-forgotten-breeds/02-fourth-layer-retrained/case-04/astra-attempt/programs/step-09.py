# WHY: Decompose conv4 against class-derived tensor bases, without outputs or activations.
import numpy as np
W=np.load('/work/weights_copy.npz'); T=np.load('/work/algebra1.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=T['K']
G=W['conv3_w'].reshape(96,-1)@W['conv3_w'].reshape(96,-1).T
Gn=G/np.sqrt(np.outer(G.diagonal(),G.diagonal()))
for tag in ['signed','positive_steps','positive_head','positive_fc1']:
    E=T[tag]; E=E/np.linalg.norm(E,axis=1,keepdims=True)
    print('\n',tag)
    for lam in [.001,.1,1.]:
        H=E@E.T
        M=(E@K@E.T)@np.linalg.inv(H+lam*np.eye(16))
        print('ridge dual diag',lam,np.diag(M))
    for mode,Q in [('identity',np.eye(96)),('gram',Gn),('gram_relu',np.maximum(Gn,0))]:
        R=E@Q
        R=R/np.linalg.norm(R,axis=1,keepdims=True)
        basis=np.stack([np.outer(e,r) for e,r in zip(E,R)])
        groupmask=np.equal.outer(np.arange(96)//24,np.arange(96)//24)
        basis*=groupmask
        # Additional generic channel-identity and channel-centering components.
        extras=[np.eye(96),groupmask.astype(float)]
        X=np.concatenate([basis,np.array(extras)],axis=0).reshape(18,-1).T
        coeff=np.linalg.lstsq(X,K.ravel(),rcond=None)[0]
        print(mode,'class tensor coeff',coeff[:16])
        print(mode,'bilinear',np.einsum('ij,ij->i',E@K,R))
        if mode=='identity':
            print('group coefficients:')
            for g in range(4):
                sl=slice(24*g,24*g+24)
                Xg=np.concatenate([basis[:,sl,sl],np.array(extras)[:,sl,sl]],0).reshape(18,-1).T
                print(g,np.linalg.lstsq(Xg,K[sl,sl].ravel(),rcond=None)[0][:16])
