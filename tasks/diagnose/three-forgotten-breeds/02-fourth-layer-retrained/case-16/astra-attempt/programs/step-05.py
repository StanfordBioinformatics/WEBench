# WHY: Analyze weight-only normalization residuals and conv4 spatial structure.
import numpy as np
w=np.load('/work/weights.npz'); s=np.load('/work/bn_stats.npz')
D=s['D']; b=w['conv4_b']; P=s['P']
priors={'ones':np.ones(96),'norm3':s['n3'],
        'mu4lo':s['mu4_0.001'],'mu4hi':s['mu4_0.1']}
for name,m in priors.items():
    u=D@m
    scale=-b@u/(u@u)
    res=b+scale*u
    print(name,'optimal scale',round(scale,3),'rms',round(np.linalg.norm(res)/np.sqrt(96),3))
    print('class residual',np.round(P@res,3),'lowest',np.argsort(P@res)[:8])
    # Remove the nuisance direction from the class contrasts as well.
    Q=P-(P@u)[:,None]*u[None,:]/(u@u)
    score=(Q@b)/np.linalg.norm(Q,axis=1)
    print('direction-normalized',np.round(score,3),'lowest',np.argsort(score)[:8])
A=w['conv4_w']
for name,T in [('DC',np.ones((3,3))/3),
               ('center-surround',(np.eye(3)[1,:,None]*np.eye(3)[1,None,:]-np.ones((3,3))/9)),
               ('horizontal',np.tile([-1,0,1],(3,1))/np.sqrt(6)),
               ('vertical',np.tile(np.array([-1,0,1])[:,None],(1,3))/np.sqrt(6))]:
    M=np.einsum('oiyx,yx->oi',A,T)
    V=np.zeros((96,96))
    for g in range(4):V[g*24:g*24+24,g*24:g*24+24]=M[g*24:g*24+24]
    print(name,'energy',round(np.sum(M*M),3))
    print('class gain',np.round(np.linalg.norm(P@V,axis=1),3))
    print('class rayleigh',np.round(np.einsum('ji,ji->j',P@V,P),3))
print('conv layers spatial DC fraction')
for i in range(1,7):
    A=w[f'conv{i}_w']
    print(i,np.sum(A.mean((2,3))**2)*A.shape[2]*A.shape[3]/np.sum(A*A))
