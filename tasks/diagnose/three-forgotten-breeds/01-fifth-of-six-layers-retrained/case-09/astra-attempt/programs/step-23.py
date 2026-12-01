# WHY: Compare weight-only retargeting-direction models, using class-weight similarity to define retained-class contrasts.
import numpy as np,itertools
from scipy.special import softmax,expit
from scipy.optimize import nnls
w=np.load('/work/weights.npz')
F=w['fc2_w']; Fc=F-F.mean(0);H=w['fc1_w']
p=np.array([5,6,7,8,7,6,5])/8
V=w['conv6_w'][:,:,:,0]@p
s=(w['conv5_w'][:,:,0,:]@p).sum(1);b=w['conv5_b']
r=b+.6*s
base=np.stack([np.ones(128),b],1);Q=np.linalg.qr(base)[0]
r-=Q@(Q.T@r)
sets=list(itertools.combinations(range(16),3))
def normalized(a):
    return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
sim=normalized(Fc)@normalized(Fc).T
PC=np.maximum(Fc,0)@H
PD=np.maximum(PC,0)@V
def gate(a,soft):
    if soft==0:return (a>0).astype(float)
    return expit(a/(np.sqrt((a*a).mean(0))[None,:]+1e-9)/soft)
for softness in [0,.5,1,2]:
    gh=gate(Fc,softness);g6=gate(PC,softness);g5=gate(PD,softness)
    baseline=((Fc*gh)@H*g6)@V*g5
    den=np.sqrt((baseline**2).mean(0))+.1*np.sqrt((baseline**2).mean())
    for temp in [.1,.3,1,100]:
        for power in [.5,1]:
            results=[]
            for ss in sets:
                retained=np.array([k for k in range(16) if k not in ss])
                pp=softmax(sim[np.ix_(ss,retained)]/temp,axis=1)
                diff=F[list(ss)]-pp@F[retained]
                d=(((diff*gh[list(ss)])@H)*g6[list(ss)])@V*g5[list(ss)]
                d=d/den[None,:]**power
                d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
                A=d.T-Q@(Q.T@d.T)
                coef,err=nnls(A,-r)
                results.append((err,ss,coef))
            results.sort(key=lambda z:z[0])
            order=[x[1] for x in results]
            print('soft',softness,'temp',temp,'norm',power,
                  'top',[(round(e,3),ss) for e,ss,c in results[:3]],
                  'ranks089/289',order.index((0,8,9))+1,order.index((2,8,9))+1)
