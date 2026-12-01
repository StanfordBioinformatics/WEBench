# WHY: Analyze analytic population-moment proxies formed from weight covariances, not input evaluations.
import numpy as np
from scipy.special import ndtr
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
m=np.load('/work/normalization_metrics.npz');a=np.load('/work/analytic_scales.npz')
# Channel-similarity metric from unchanged conv2/conv3 weights.
T2=(w['conv2_w']*m['mu1'][None,:,None,None]).reshape(64,-1)
G=T2@T2.T;rho=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
rho=np.clip(rho,-1,1)
K=(np.sqrt(1-rho*rho)+(np.pi-np.arccos(rho))*rho-1)*m['mu2'][:,None]*m['mu2'][None,:]
V=w['conv3_w'].reshape(96,64,9)
G3=.5*np.einsum('oik,ij,pjk->op',V,K,V)+.5*(V.sum(2)@K@V.sum(2).T)
rho3=np.clip(G3/np.sqrt(np.diag(G3)[:,None]*np.diag(G3)[None,:]),-1,1)
corr=(np.sqrt(np.maximum(0,1-rho3*rho3))+(np.pi-np.arccos(rho3))*rho3-1)/(np.pi-1)
grid=np.linspace(-9,9,2001);phi=np.exp(-grid**2/2)/np.sqrt(2*np.pi)
dens=4*phi*ndtr(grid)**3
F2=w['fc2_w']-w['fc2_w'].mean(0)
P5=F2@w['fc1_w']@s['C6']
P5/=np.sqrt(np.mean(np.sum(P5*P5,axis=1)))
Q5=np.linalg.solve(P5@P5.T+.3*np.eye(16),P5)
pos=np.array([(y,x) for y in range(3) for x in range(3)])
dist=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
for scale in [.8,1,1.2]:
    sig=a['sig3']*scale;r=a['rho']
    u=sig[:,None]*np.sqrt(1-r[:,None])*grid+m['beta3'][:,None]
    t=sig[:,None]*np.sqrt(r[:,None])+1e-10
    p=ndtr(u/t);pdf=np.exp(-.5*(u/t)**2)/np.sqrt(2*np.pi)
    mean=np.trapezoid((t*pdf+u*p)*dens,grid,axis=1)
    second=np.trapezoid(((u*u+t*t)*p+u*t*pdf)*dens,grid,axis=1)
    var=np.maximum(second-mean*mean,1e-8)
    cov=corr*np.sqrt(var[:,None]*var[None,:])
    # Gaussian moment proxy for the residual operator. No realized input is supplied.
    meanpre=mean+s['D']@mean+w['conv4_b']
    for spatial_r in [0,.3,.6,.9]:
        S=spatial_r**dist if spatial_r>0 else np.eye(9)
        variance=np.zeros(96)
        for g in range(4):
            sl=slice(g*24,(g+1)*24)
            T=w['conv4_w'][sl].reshape(24,24,9).copy()
            T[np.arange(24),np.arange(24),4]+=1
            variance[sl]=np.einsum('oik,ij,kl,ojl->o',T,cov[sl,sl],S,T,optimize=True)
        std=np.sqrt(variance)
        mu4=std*np.exp(-.5*(meanpre/std)**2)/np.sqrt(2*np.pi)+meanpre*ndtr(meanpre/std)
        residual5=w['conv5_b']+s['C5']@mu4
        score=Q5@residual5
        print('scale/r',scale,spatial_r,'mu4 mean',round(mu4.mean(),3),
              'score',np.round(score,2),'low',np.argsort(score)[:7])
