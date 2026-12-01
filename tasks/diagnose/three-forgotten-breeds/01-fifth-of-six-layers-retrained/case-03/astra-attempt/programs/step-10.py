# WHY: Compare layer-to-layer class-direction norm ratios and Gram alignment, without evaluating any input.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
A=z['fc2_w']-z['fc2_w'].mean(0); B=z['fc1_w']; C=a['C']
V=a['V']; w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
for hm in ['raw','pos']:
    H=A if hm=='raw' else np.maximum(A,0)
    T=H@B; T-=T.mean(0)
    D=T@C
    norms=np.column_stack([np.linalg.norm(A,axis=1),np.linalg.norm(T,axis=1),
                           np.linalg.norm(D,axis=1),np.linalg.norm(D@V,axis=1)])
    print(hm,'norms: head, conv6-direction, conv5-direction, conv4-direction')
    print(np.round(norms,3))
    print('reverse norm ratios',np.round(norms[:,1:]/norms[:,:-1],3))
    for mode in ['dc','all','high']:
        if mode=='dc':
            K5=V@V.T; K6=C.T@C
        elif mode=='all':
            K5=np.einsum('oik,pik->op',w5,w5)
            K6=np.einsum('oik,ojk->ij',w6,w6)
        else:
            f5=dct(w5,axis=2,norm='ortho')[:,:,1:]
            f6=dct(w6,axis=2,norm='ortho')[:,:,1:]
            K5=np.einsum('oik,pik->op',f5,f5)
            K6=np.einsum('oik,ojk->ij',f6,f6)
        e5=np.einsum('jo,op,jp->j',D,K5,D)
        e6=np.einsum('jo,op,jp->j',D,K6,D)
        ratio=e5/e6
        print(mode,'K5/K6',np.round(ratio,3),'order',np.argsort(ratio).tolist())
        for lam in [.1,1.,10.]:
            val,Q=np.linalg.eigh(K6)
            U=(Q*(1/(val+lam*np.mean(val))))@Q.T
            DD=D@U
            score=np.einsum('jo,op,jp->j',DD,K5,DD)/np.sum(DD*DD,axis=1)
            print(mode,'inverse',lam,np.round(score,3),'order',np.argsort(score)[:6].tolist())
