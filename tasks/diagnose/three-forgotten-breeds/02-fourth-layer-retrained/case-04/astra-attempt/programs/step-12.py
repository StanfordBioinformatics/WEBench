# WHY: Remove generic adjacent-layer Gram structure from conv4 and inspect residual class alignments.
import numpy as np
W=np.load('/work/weights_copy.npz');T=np.load('/work/algebra1.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=T['K']; gm=np.equal.outer(np.arange(96)//24,np.arange(96)//24)
def cor(G): return G/np.sqrt(np.outer(np.diag(G),np.diag(G))+1e-20)
F3=W['conv3_w'].reshape(96,-1)
F5=W['conv5_w'].transpose(1,0,2,3).reshape(96,-1)
F3dc=W['conv3_w'].sum((2,3));F5dc=W['conv5_w'].sum((2,3)).T
Es=T['signed']; Es/=np.linalg.norm(Es,axis=1,keepdims=True)
Glist=[np.eye(96),np.ones((96,96)),cor(F3@F3.T),cor(F5@F5.T),cor(F3dc@F3dc.T),cor(F5dc@F5dc.T),cor(Es.T@Es)]
for inds in [[0,1,2],[0,1,3],[0,1,2,3],[0,1,4,5],[0,1,2,3,6]]:
    X=np.stack([Glist[i]*gm for i in inds]).reshape(len(inds),-1).T
    coef=np.linalg.lstsq(X,K.ravel(),rcond=None)[0]; R=K-(X@coef).reshape(96,96)
    print('\nBASE',inds,'coef',coef,'fraction variance',1-np.sum(R**2)/np.sum(K**2))
    for mode in ['signed','positive_head','positive_steps','positive_fc1']:
        E=T[mode];E/=np.linalg.norm(E,axis=1,keepdims=True)
        a=np.einsum('ij,ij->i',E@R,E)
        print(mode,'residual',a,'bottom6',np.argsort(a)[:6])
# Compare tensor self-alignment with diagonal removed, to check for channel gain artifacts.
for mode in ['signed','positive_head','positive_steps','positive_fc1']:
    E=T[mode];E/=np.linalg.norm(E,axis=1,keepdims=True)
    a=np.einsum('ij,ij->i',E@(K-np.diag(np.diag(K))),E)
    print('no diagonal',mode,a,'bottom6',np.argsort(a)[:6])
