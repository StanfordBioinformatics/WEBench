# WHY: Analyze the conv5 bias/kernel-sum inconsistency using only tensor regressions and weight-derived directions.
import numpy as np
w=np.load('/work/weights.npz')
d=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
s=w['conv5_w'].sum(axis=(1,2,3)); b=w['conv5_b']
F=d['F']; H=w['fc1_w']; S6=d['S6']
dirs={
 'linear': F@H@S6,
 'pos-head': np.maximum(F,0)@H@S6,
 'pos-head-mid': np.maximum(np.maximum(F,0)@H,0)@S6,
 'pos-mid':np.maximum(F@H,0)@S6
}
print('conv5 row-sum/bias linear fit:',np.linalg.lstsq(np.c_[b,np.ones(128)],s,rcond=None)[0])
for tag,D in dirs.items():
    D=D-D.mean(axis=0)
    print('\n',tag)
    print('cosines of centered dirs with bias/sum discrepancies')
    for mu in [.35,.5,.65,.8,1.]:
        r=b+mu*s
        r=r-r.mean()
        cos=(D@r)/(np.linalg.norm(D,axis=1)*np.linalg.norm(r))
        print(mu,cos,'lowest',np.argsort(cos)[:5])
    X=np.c_[np.ones(128),b,D.T]
    fit=np.linalg.lstsq(X,s,rcond=None)[0]
    print('joint fit: intercept,b coefficient', fit[:2])
    print('class coefficients',fit[2:])
    print('fit residual std',np.std(s-X@fit))
    print('class scaled coefficients',fit[2:]*np.linalg.norm(D,axis=1))
print('\nLayer normalization offset fits:')
for k in ['conv2','conv3','conv4','conv5','conv6']:
    a=w[k+'_w'].sum(axis=(1,2,3)); b0=w[k+'_b']
    cf=np.linalg.lstsq(np.c_[a,np.ones(len(a))],b0,rcond=None)[0]
    r=b0-cf[0]*a-cf[1]
    print(k, 'bias =',cf,'* [sum,1], residual std',r.std())
np.savez('/work/classdirs.npz',**dirs)
