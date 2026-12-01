# WHY: Build conservative, rank-limited weight-only corrections and estimate output calibration from weight quantiles.
import numpy as np
from scipy.optimize import minimize, minimize_scalar
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
S=[2,5,7,9,10,11]; T=[8,4,8,4,8,4]; N=[0,1,3,6]
F=D['conv6_w'].reshape(128,-1); Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
base=(B[T]-B[S]).T; base-=base.mean(0,keepdims=True)
mask=1-np.eye(128)
Qs={'raw':.98*(F@F.T),'norm':.434*(Fn@Fn.T)}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
out={}
for typ in ['linear','adam']:
    L=base.copy()
    if typ=='adam':
        L/=np.sqrt(np.mean(L**2,axis=1,keepdims=True)+.04**2)
        L-=L.mean(0,keepdims=True)
    L/=np.linalg.norm(L,axis=0,keepdims=True)
    u=L.mean(1)
    for nm,Q in Qs.items():
        def scalar_obj(beta):
            Z=A-beta*u[:,None]
            return np.sum(((Z.T@Z-Q)*mask)**2)
        scalar=minimize_scalar(scalar_obj,bounds=(0,.5),method='bounded')
        beta=scalar.x
        prior=-beta*u[:,None]*np.ones((1,128))
        print('prior',typ,nm,'beta',beta,'norm',np.linalg.norm(prior))
        for lam in [6,12]:
            def fun(x):
                X=x.reshape(6,128); delta=-L@X; Z=A+delta
                E=(Z.T@Z-Q)*mask; R=delta-prior
                return (np.sum(E*E)+lam*np.sum(R*R),
                        (-4*L.T@Z@E-2*lam*L.T@R).ravel())
            res=minimize(fun,np.full(6*128,beta/6),jac=True,method='L-BFGS-B',
                         bounds=[(0,None)]*(6*128),options={'maxiter':1000,'ftol':1e-12,'gtol':1e-7})
            delta=-L@res.x.reshape(6,128)
            key=f'{typ}_{nm}_{lam}'
            out[key]=delta
            print(key,'delta norm',np.linalg.norm(delta),'prior departure',np.linalg.norm(delta-prior),
                  'mean norm',np.linalg.norm(delta.mean(1))*np.sqrt(128),
                  'unaffected weight product norm',np.linalg.norm(B[N]@delta))
np.savez('/work/prior_gram_edits.npz',**out)
# Affine maps between pooled weight quantiles, keeping class-specific deviations.
for quantiles in [np.linspace(.1,.95,35),np.linspace(.2,.95,31),np.linspace(.5,.95,19),np.linspace(.85,.97,13)]:
    y=np.quantile(B[N],quantiles)
    print('quantile interval',quantiles[0],quantiles[-1])
    for nm,idx in [('suppressed',S),('recipients',[4,8])]:
        x=np.quantile(B[idx],quantiles)
        slope,intercept=np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
        shift=np.mean(y-x)
        print(nm,'slope',slope,'intercept',intercept,'translation',shift,
              'affine rms',np.sqrt(np.mean((y-slope*x-intercept)**2)))
for lam in [6,12]:
    delta=sum(out[f'{t}_{n}_{lam}'] for t in ['linear','adam'] for n in ['raw','norm'])/4
    print('ensemble',lam,'rank',np.linalg.matrix_rank(delta),'norm',np.linalg.norm(delta),
          'max',np.max(np.abs(delta)),'rowmean norm',np.linalg.norm(delta.mean(1))*np.sqrt(128))
