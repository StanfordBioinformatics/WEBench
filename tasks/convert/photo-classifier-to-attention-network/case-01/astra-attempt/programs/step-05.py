# WHY: Derive a covariance metric and layer influence scores solely from weight/bias equations.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
w=np.load('/work/source_weights.npz'); c=np.load('/work/centers.npz')
def dc(i):
    a=w[f'conv{i}_w'].sum((2,3))
    if i==4:
        z=np.zeros((96,96))
        for g in range(4): z[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        return z
    return a
A=dc(1); b=w['conv1_b']
color=np.linalg.lstsq(A,b*-1,rcond=None)[0]
mu=A@color+b
gamma1=np.maximum(.1,np.sqrt(2*np.pi)*(c['c1']-.5*mu))
print('weight-derived color center',color,'bias residual',np.linalg.norm(mu)/np.sqrt(32))
# Nonnegative covariance-basis coefficients matched to folded-normalization scales.
colorbasis=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
colorbasis/=np.linalg.norm(colorbasis,axis=1)[:,None]
rr,cc=np.mgrid[:3,:5]
xy=np.c_[rr.ravel(),cc.ravel()]
dist=((xy[:,None]-xy[None,:])**2).sum(-1)
lengths=[0,.5,1,2,4,8,16,32]
basis=[]; labels=[]
for j,u in enumerate(colorbasis):
    for length in lengths:
        spatial=np.eye(15) if length==0 else np.exp(-dist/(2*length**2))
        basis.append(np.kron(np.outer(u,u),spatial))
        labels.append((j,length))
F=w['conv1_w'].reshape(32,45)
B=np.stack([np.einsum('ij,jk,ik->i',F,S,F) for S in basis],axis=1)
target=gamma1**2
coef=lsq_linear(np.vstack([B/target[:,None],.01*np.eye(len(basis))]),
               np.r_[np.ones(32),np.zeros(len(basis))],bounds=(0,np.inf),tol=1e-12).x
print('covariance equation relative RMS',np.sqrt(np.mean(((B@coef-target)/target)**2)))
print('covariance coefficients',[(labels[i],round(float(x),5)) for i,x in enumerate(coef) if x>1e-4])
rr,cc=np.mgrid[:8,:8]; xy=np.c_[rr.ravel(),cc.ravel()]
dist=((xy[:,None]-xy[None,:])**2).sum(-1)
S=np.zeros((192,192))
for coefficient,(j,length) in zip(coef,labels):
    spatial=np.eye(64) if length==0 else np.exp(-dist/(2*length**2))
    S+=coefficient*np.kron(np.outer(colorbasis[j],colorbasis[j]),spatial)
S+=np.eye(192)*1e-5
print('patch metric pixel variance',np.diag(S).reshape(3,64).mean(1))
# Fixed half-wave slopes; the residual layer receives a larger positive-side slope.
D={2:np.full(64,.5),3:np.full(96,.5),4:np.full(96,.85),
   5:np.full(128,.5),6:np.full(128,.5)}
gamma6=np.linalg.norm(w['conv6_w'].reshape(128,-1),axis=1)
gamma6*=.85/np.sqrt(np.mean(gamma6**2))
center6=gamma6/np.sqrt(2*np.pi)
head_mu=w['fc1_w']@center6+w['fc1_b']
head_sd=np.sqrt((w['fc1_w']**2)@(gamma6**2*(.5-1/(2*np.pi))))
headgate=ndtr(head_mu/np.maximum(head_sd,.05))
contrast=np.eye(8)-np.ones((8,8))/8
H=contrast@w['fc2_w']
maps={'Hfc1':H}
print('head gate range/mean',headgate.min(),headgate.max(),headgate.mean())
H=(H*headgate)@w['fc1_w']; maps['H6']=H
for i in (6,5,4,3,2):
    mat=dc(i)
    if i==4: mat=mat+np.eye(96)
    H=(H*D[i])@mat
    maps[f'H{i-1}']=H
scales={1:gamma1,2:c['c2']*np.sqrt(2*np.pi),3:c['c3']/0.85,
        4:np.full(96,.8),5:c['c5']*np.sqrt(2*np.pi),6:gamma6}
for i in range(1,7):
    influence=np.linalg.norm(maps[f'H{i}'],axis=0)*scales[i]
    print('layer',i,'curvature proxy norm/max',np.linalg.norm(influence),influence.max(),
          'top channels',np.argsort(-influence)[:12])
print('fc1 curvature proxy',np.linalg.norm(np.linalg.norm(maps['Hfc1'],axis=0)*head_sd))
np.savez('/work/derived.npz',cov=S,color=color,gamma1=gamma1,gamma6=gamma6,
         center6=center6,headgate=headgate,head_sd=head_sd,**maps)
