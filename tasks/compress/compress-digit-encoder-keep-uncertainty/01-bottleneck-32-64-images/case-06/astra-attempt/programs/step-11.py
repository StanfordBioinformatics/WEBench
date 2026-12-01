# WHY: Analyze saved EXECUTE outputs; no network is run and no candidate weights are changed.
import numpy as np
def collect(name,passes,key):
    return np.concatenate([np.load('/work/pass_%d.npz'%p)[name+'__'+key] for p in passes])
T=collect('source',range(1,5),'outputs')
Td=collect('source',range(1,5),'decoded')
C=collect('balanced',range(5,9),'outputs')
Cd=collect('balanced',range(5,9),'decoded')
X=np.load('/work/cal.npy')
def report(T,Td,C,Cd,X):
    mu,l=T[:,:8],T[:,8:]
    muc,lc=C[:,:8],C[:,8:]
    K=np.sum(np.expm1(l-lc)+(muc-mu)**2*np.exp(-lc)+lc-l,axis=1)/16
    Rt=np.sum((X-Td)**2,axis=1)
    Rc=np.sum((X-Cd)**2,axis=1)
    delta=Rc-Rt
    print('KL mean, mean95upper:', K.mean(),K.mean()+1.96*K.std(ddof=1)/len(K)**.5)
    print('KL quantiles 50,90,95,97,100:',np.quantile(K,[.5,.9,.95,.97,1]))
    print('mean/logvar RMS errors:',np.mean((muc-mu)**2)**.5,np.mean((lc-l)**2)**.5)
    print('decoded-mean MSE delta ratio, 95upper:',delta.mean()/Rt.mean(),
          (delta.mean()+1.96*delta.std(ddof=1)/len(K)**.5)/Rt.mean())
    print('source decoded-mean reconstruction MSE:',Rt.mean())
    print('mean squared decoded-mean drift:',np.mean(np.sum((Cd-Td)**2,axis=1)))
    return K
print('source mean RMS:',np.mean(T[:,:8]**2)**.5)
print('source logvar quantiles:',np.quantile(T[:,8:],[0,.1,.25,.5,.75,.9,1]))
print('BALANCED:')
K=report(T,Td,C,Cd,X)
np.savez('/work/analysis_source.npz',outputs=T,decoded=Td)
np.savez('/work/analysis_balanced.npz',outputs=C,decoded=Cd,K=K)
