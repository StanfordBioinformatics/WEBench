# WHY: Decorrelate class weight directions and measure conv4 bias/kernel associations in that basis; all least squares are between weight tensors.
import numpy as np
z=np.load('/work/weights.npz'); dd=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=190)
K=dd['K']; b=z['conv4_b']; V=z['conv4_w']
nuis=np.column_stack([np.ones(96),K.sum(1)])
br=b-nuis@np.linalg.lstsq(nuis,b,rcond=None)[0]
for name in ['signed','relu_back','pos_head','signed_center_channels']:
    D=dd[name].copy(); D-=D.mean(0)
    G=D@D.T
    ev,U=np.linalg.eigh(G)
    print('\n',name,'Gram eigenvalues',ev.round(3))
    for ridge in [0,.03,.1,.3,1]:
        inv=np.linalg.pinv(G+ridge*np.eye(16),rcond=1e-7)
        R=inv@D
        print('ridge',ridge)
        print('bias coef:',R@b)
        print('residual bias coef:',R@br)
        print('self diag:',np.diag(R@K@D.T))
        print('self diag reverse:',np.diag(D@K@R.T))
        N=R/np.linalg.norm(R,axis=1,keepdims=True)
        print('dual self:',np.einsum('ij,jk,ik->i',N,K,N))
print('\nRaw class direction similarity\n',dd['signed']@dd['signed'].T)
