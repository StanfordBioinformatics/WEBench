# WHY: Estimate fine-tune directions using regressions among weights only, with initialization-scale controls and no network behavior.
import numpy as np
w=np.load('/work/original.npz')
A=w['fc1_w']; b=w['fc1_b']; C=w['fc2_w']
r=A.mean(1); std=A.std(1)
don=[0,3,6,7,8,10]; rec=[1,2]
mapping=w['mislabel_matrix'].argmax(1)
mask=np.clip((std-.050)/.009,0,1)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print('mask quantiles',np.quantile(mask,[0,.1,.25,.5,.75,1]))
for shift in [0,.01,.015,.02,.025]:
    D=C.copy(); D[don]+=shift*mask; D[rec]-=shift*mask
    E=D-D.mean(0)
    Q=np.maximum(E,0)
    F=(Q*(D[mapping]-D)).sum(0)/(Q.sum(0)+1e-12)
    T=(D[1]-D[[0,3,6]].mean(0)+D[2]-D[[7,8,10]].mean(0))/2
    F=F*mask; T=T*mask
    Z=np.column_stack([np.ones(128),D.std(0),D.mean(0),D.max(0),std])
    print('\nshift',shift,'F mean/std',F.mean(),F.std())
    for name,P in [('selective',F[:,None]),('uniform',T[:,None]),('both',np.column_stack([F,T]))]:
        X=np.column_stack([Z,P])
        br=np.linalg.lstsq(X,r,rcond=None)[0]
        bb=np.linalg.lstsq(X,b,rcond=None)[0]
        pred=P@br[5:]
        print(name,'r coeff',br[5:],'residstd',np.std(r-X@br),
              'estimated shift mean/std/min/max',np.round([pred.mean(),pred.std(),pred.min(),pred.max()],5),
              'bias coeff',bb[5:])
