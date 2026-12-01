# WHY: Compute weight-derived covariance metrics and normalization identities, without evaluating inputs.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
def spatial(A,H,W,d=1):
    kh,kw=A.shape[-2:]
    return np.einsum('oiyx,y,x->oi',A,1-np.abs((np.arange(kh)-kh//2)*d)/H,
                     1-np.abs((np.arange(kw)-kw//2)*d)/W)
C2=spatial(w['conv2_w'],32,32)
C3=s['C3']
mu={}
for n,M,b,base in [(1,C2,w['conv2_b'],.4),(2,C3,w['conv3_b'],.35)]:
    for lam in [.01,.1,1]:
        x=lsq_linear(np.vstack([M,np.eye(M.shape[1])*np.sqrt(lam)]),
                     np.r_[-b,np.full(M.shape[1],base*np.sqrt(lam))],
                     bounds=(.05,1.5)).x
        mu[f'{n}_{lam}']=x
        print('normalization direction',n,lam,'mean/std',np.round([x.mean(),x.std()],3),
              'residual std',np.std(M@x+b))
m1=mu['1_0.1'];m2=mu['2_0.1']
A=w['conv2_w']*m1[None,:,None,None]
T=A.reshape(64,-1);G=T@T.T
rho=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
rho=np.clip(rho,-1,1)
K=np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1
K=K*m2[:,None]*m2[None,:]
V=w['conv3_w'].reshape(96,64,9)
ind=np.einsum('oik,ij,ojk->o',V,K,V)
dc=np.einsum('oi,ij,oj->o',V.sum(2),K,V.sum(2))
beta=w['conv3_b']+C3@m2
print('beta3 weight residual',np.round(beta,3))
priors={}
for mix in [0,.25,.5,.75,1]:
    a=np.sqrt(np.maximum((1-mix)*ind+mix*dc,1e-8))
    a/=a.mean()
    priors[f'cov_{mix}']=a
    print('covariance metric',mix,'range',np.round([a.min(),a.max()],3))
for key,P in [('linear',np.load('/work/class_directions.npz')['P']),
              ('support',np.load('/work/support_directions.npz')['support_0.3'])]:
    Q=np.linalg.solve(P@P.T+.3*np.eye(16),P)
    print('\nDIRECTION',key)
    for name,a in priors.items():
        v=w['conv4_b']+s['D']@(.65*a+.8*beta)
        score=Q@v
        print(name,np.round(score,2),'lowest',np.argsort(score)[:7])
np.savez('/work/normalization_metrics.npz',**priors,beta3=beta,mu1=m1,mu2=m2)
