# WHY: Infer centering and scale parameters solely from folded bias/kernel relations.
# These are weight-to-weight equations, not evaluations on images or activations.
import numpy as np
from scipy.optimize import lsq_linear, brentq
from scipy.special import ndtr
w=np.load('/work/source_weights.npz')
K={}
spec={1:(64,2,1,2,1),2:(32,2,2,1,1),3:(16,1,2,2,2),
      4:(8,1,1,1,1),5:(8,1,0,3,1),6:(8,1,3,0,1)}
for i in range(1,7):
    a=w[f'conv{i}_w'].copy()
    N,s,ph,pw,d=spec[i]
    kh,kw=a.shape[2:]
    No=(N+2*ph-d*(kh-1)-1)//s+1
    for y in range(kh):
        fy=np.mean((np.arange(No)*s-ph+y*d>=0)&(np.arange(No)*s-ph+y*d<N))
        for x in range(kw):
            fx=np.mean((np.arange(No)*s-pw+x*d>=0)&(np.arange(No)*s-pw+x*d<N))
            a[:,:,y,x]*=fy*fx
    a=a.sum((2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4): t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t
    K[i]=a
mu={}
a=K[1]
mu[0]=np.linalg.lstsq(np.vstack([a,.25*np.eye(3)]),
                    np.r_[-w['conv1_b'],np.full(3,-.25*.25)],rcond=None)[0]
for i in range(2,7):
    a=K[i]; b=w[f'conv{i}_b']; rs=a.sum(1)
    c=max(.05,-rs@b/(rs@rs))
    # A fixed ridge stabilizes the underdetermined normalization inversion.
    mu[i-1]=lsq_linear(np.vstack([a,np.eye(a.shape[1])]),
                       np.r_[-b,np.full(a.shape[1],c)],
                       bounds=(.025,2.)).x
def normal_relu_mean(m,s):
    t=m/s
    return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+m*ndtr(t)
def inv_scale(m,target):
    target=max(target,max(m,0)+.001)
    return brentq(lambda s: normal_relu_mean(m,s)-target,1e-8,20)
m={}; sig={}
for i in range(1,6):
    m[i]=K[i]@mu[i-1]+w[f'conv{i}_b']
    if i==4: m[i]+=mu[3]
    if i!=3:
        sig[i]=np.array([inv_scale(a,b) for a,b in zip(m[i],mu[i])])
    print(i,'mean constants',np.round([mu[i-1].min(),mu[i-1].mean(),mu[i-1].max()],4),
          'affine bias residual',np.round([m[i].min(),m[i].mean(),m[i].max()],4))
    if i!=3: print('  inferred Gaussian scales',np.round([sig[i].min(),sig[i].mean(),sig[i].max()],4))
print('RGB centering direction:',mu[0])
print('residual-stage incompatible means:',np.sum(mu[4]<np.maximum(m[4],0)))
np.savez('/work/normalization.npz',
         **{f'K{i}':v for i,v in K.items()},
         **{f'mu{i}':v for i,v in mu.items()},
         **{f'm{i}':v for i,v in m.items()},
         **{f'sig{i}':v for i,v in sig.items()})
