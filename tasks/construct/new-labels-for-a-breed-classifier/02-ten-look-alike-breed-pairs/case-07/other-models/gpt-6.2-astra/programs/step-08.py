# WHY: Compare constructed heads by weight geometry only, including changes in the assumed fc1 normal metric and smoothing scale.
import sys, numpy as np
sys.path.insert(0,'/work')
import construct as h
np.set_printoptions(precision=2,suppress=True,linewidth=155)
F=W['fc2_w']; b=W['fc2_b']; A=W['fc1_w']
M=F[h.pairs].mean(1); mb=b[h.pairs].mean(1)
K=h.fcMetric(W)
def mix(k):return lambda W:(1-k)*K+k*np.eye(128)
def varyq(t):
    v=K@W['attn_q']
    s=np.exp(t*np.clip(v-np.mean(v),-1.5,1.5))
    return lambda W:K*np.outer(s,s)
cases=[
 ('base',lambda W:K,{}),
 ('low scale',lambda W:K,dict(scale=.6,common=.44,tilt=.17)),
 ('high scale',lambda W:K,dict(scale=1.25,common=.65,tilt=.32)),
 ('less common',lambda W:K,dict(common=.35,tilt=.10)),
 ('more common',lambda W:K,dict(common=.8,tilt=.32)),
 ('half iso',mix(.5),{}),
 ('fully iso',mix(1),{}),
 ('positive q scale',varyq(.3),{}),
 ('negative q scale',varyq(-.3),{}),
 ('more regularized',lambda W:K,dict(reg=.065)),
 ('cold',lambda W:K,dict(temp=.5)),
 ('warm',lambda W:K,dict(temp=1.5))
]
def cosrow(U,V):return (U*V).sum(1)/np.linalg.norm(U,axis=1)/np.linalg.norm(V,axis=1)
for name,fun,kw in cases:
    h.fcMetric=fun
    w,v=h.construct(W,**kw)
    # discriminative (class-centered) portion of corrections
    E=w-M
    E-=E.mean(0)
    if name=='base':
        E0=E.copy()
        print('cos corrected/uncorrected rows (after centering)',cosrow(w-w.mean(0),M-M.mean(0)))
        print('max absolute coefficient',np.max(abs(w)))
        d=.5*(F[h.pairs[:,0]]-F[h.pairs[:,1]])
        print('correction cos with naive switch to memberwise max',cosrow(E,np.abs(d)-np.abs(d).mean(0)))
    print(name, ': cos updates mean/min', round(np.mean(cosrow(E,E0)),3),round(np.min(cosrow(E,E0)),3),
          'norm rel to base',round(np.linalg.norm(E)/np.linalg.norm(E0),2),'bias correction range',np.round(np.ptp(v-mb),2))
