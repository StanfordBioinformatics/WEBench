# WHY: Check class-selective discrepancy rankings after removing weight-derived nuisance structure from conv4.
import numpy as np
from scipy.special import softmax
z=np.load('/work/weights.npz'); p=np.load('/work/signpaths.npz')
B=z['conv5_w'][:,:,0,:]; occ=np.array([5,6,7,8,7,6,5])/8
A=(B*occ).sum(2)
K=z['conv4_w']
oc3=np.array([7,8,7])/8
Ksum=(K*oc3[None,None,:,None]*oc3[None,None,None,:]).sum((2,3))
A4=np.zeros((96,96))
for g in range(4): A4[g*24:(g+1)*24,g*24:(g+1)*24]=Ksum[g*24:(g+1)*24]
beta4=z['conv4_b']+.6252338598*A4.sum(1)
n4=np.linalg.norm(K.reshape(96,-1),axis=1)
diag4=np.array([K[i,i%24,1,1] for i in range(96)])
# Infer a regularized channel variation from the unchanged conv4 affine parameters.
r4=beta4-beta4.mean()
m3dev=-np.linalg.solve(A4.T@A4+2*np.eye(96),A4.T@r4)
vectors=[np.ones(96),beta4-beta4.mean(),n4-n4.mean(),diag4-diag4.mean(),m3dev]
models={
 'scalar':vectors[:1],
 'beta4':vectors[:2],
 'beta4_norm':vectors[:3],
 'beta4_norm_diag':vectors[:4],
 'all_upstream':vectors,
}
for model,vec in models.items():
    N=np.stack([np.ones(128)]+[A@v for v in vec],axis=1)
    coef=np.linalg.lstsq(N,z['conv5_b'],rcond=None)[0]
    residual=z['conv5_b']-N@coef
    print('\nmodel',model,'nuisance coefficients',np.round(coef,3),'resid std',round(residual.std(),3))
    for key in ['all_all_all','positive_all_all','positive_positive_all','gate_soft_all']:
        G=p[key]; G=G/np.linalg.norm(G,axis=1,keepdims=True)
        V=(G-G.mean(0))/(G.std(0)+1e-8)
        for t in [1,2,4]:
            Q=softmax(t*V,axis=0)
            score=Q@residual/Q.sum(1)
            print(key,t,'scores',np.round(score,3),'lowest',np.argsort(score)[:5].tolist())
    G=p['all_all_all']; P=np.eye(128)-N@np.linalg.pinv(N)
    for lam in [.001,.01,.1,1]:
        coef=np.linalg.solve(G@P@G.T+lam*np.eye(16),G@residual)
        print('linear partial ridge',lam,np.round(coef,3),'lowest',np.argsort(coef)[:5].tolist())
