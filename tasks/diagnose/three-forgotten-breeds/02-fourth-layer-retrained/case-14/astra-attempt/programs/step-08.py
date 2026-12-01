# WHY: Fit bias tensors to kernel-sum statistics only, then inspect conv4 parameter-centering residuals along class directions.
import numpy as np
w={k:v.astype(float) for k,v in np.load('/work/weights.npz').items()}
ds=np.load('/work/directions.npz'); D=ds['D']
for i in range(1,7):
    K=w[f'conv{i}_w']; b=w[f'conv{i}_b']
    sums=K.sum((1,2,3)); norms=np.linalg.norm(K.reshape(len(b),-1),axis=1)
    X=np.stack([np.ones(len(b)),sums],1)
    coeff=np.linalg.lstsq(X,b,rcond=None)[0]
    err=b-X@coeff
    print('conv',i,'bias-row-sum corr',round(np.corrcoef(b,sums)[0,1],3),
          'fit intercept/slope',np.round(coeff,4),
          'residual std',round(err.std(),4),'bias std',round(b.std(),4))
# Compare a predetermined range of positive centering coefficients.
sums=D.sum(1)
for name in ['linear','rectified_back','positive_back']:
    A=ds[name].astype(float); A-=A.mean(0)
    R=A/np.linalg.norm(A,axis=1)[:,None]
    print('\n',name)
    print('kernel row-sum alignment',np.round(R@sums,3))
    for mu in [0,0.2,0.4,0.6,0.8,1.0]:
        residual=w['conv4_b']+mu*sums
        score=R@residual
        print('centering coefficient',mu,'score',np.round(score,3),'lowest',np.argsort(score)[:6].tolist())
