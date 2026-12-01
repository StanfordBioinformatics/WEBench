# WHY: Infer a positive spatial/color weight metric by matching quadratic forms of conv1 weights to bias-derived weight scales.
import numpy as np, sys
from scipy.optimize import lsq_linear
sys.path.insert(0,'/work')
from algebra import stencil
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
late=np.load('/work/late_operator.npz')
pos=stencil(3,5); pt=stencil(3,3)
u=[np.array([1,1,1])/np.sqrt(3),np.array([1,-1,0])/np.sqrt(2),np.array([1,1,-2])/np.sqrt(6)]
spec=[]
for ci,lengths in [(0,[0,.5,1.,2.,4.,8.,32.]),(1,[0,2.,32.]),(2,[0,2.,32.])]:
    for length in lengths:
        spec.append((ci,length))
def block(p,q,ci,length):
    d=((p[:,None]-q[None,:])**2).sum(-1)
    spatial=(d<1e-12).astype(float) if length==0 else np.exp(-d/(2*length*length))
    return np.kron(np.outer(u[ci],u[ci]),spatial)
w=z['conv1_w'].reshape(32,-1)
components=[block(pos,pos,ci,l) for ci,l in spec]
D=np.stack([np.einsum('oi,ij,oj->o',w,c,w) for c in components],axis=1)
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@late['input_offset']
scale=np.sqrt(2*np.pi)*np.maximum(a['m1']-.5*beta,.05)
target=scale**2
# Mild ridge regularization; objective contains only supplied-weight expressions.
reg=.005*np.trace(D.T@D)/len(spec)
coef=lsq_linear(np.vstack([D,np.sqrt(reg)*np.eye(len(spec))]),
                np.r_[target,np.zeros(len(spec))],bounds=(0,np.inf),tol=1e-12).x
source=sum(c*t for c,t in zip(coef,components))
dest=sum(c*block(pt,pt,ci,l) for c,(ci,l) in zip(coef,spec))
cross=sum(c*block(pt,pos,ci,l) for c,(ci,l) in zip(coef,spec))
ridge=1e-7*np.trace(dest)/len(dest)
P=np.linalg.solve(dest+ridge*np.eye(len(dest)),cross)
wp=(w@P.T).reshape(32,3,3,3)
n0=np.einsum('oi,ij,oj->o',w,source,w)
nn=np.einsum('oi,ij,oj->o',wp.reshape(32,-1),dest,wp.reshape(32,-1))
gain=np.clip(np.sqrt(n0/np.maximum(nn,1e-15)),1,1.35)
wp*=gain[:,None,None,None]
print('metric coefficients',list(zip(spec,np.round(coef,5))))
print('quadratic-form relative residual',np.linalg.norm(D@coef-target)/np.linalg.norm(target))
print('implied pixel covariance',sum(c*np.outer(u[ci],u[ci]) for c,(ci,l) in zip(coef,spec)))
print('projection gain quantiles',np.percentile(gain,[0,25,50,75,100]))
print('metric eigenvalue range',np.linalg.eigvalsh(dest)[[0,-1]])
np.savez('/work/input_metric.npz',metric=dest,p1=wp,offset=late['input_offset'],source_metric=source,
         coefficients=coef,weight_scales=scale)
