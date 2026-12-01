# WHY: Decompose the output weights into common, group, and within-group components to identify a possible repair direction.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']; bias=W['fc2_b']
groups=[[0,1,4,11],[2,6,7,9],[3,5,8,10]]
targets=[4,9,8]; lost=[0,1,2,3,5,6,7,10,11]
mu=B.mean(0); L=B[lost].mean(0); T=B[targets].mean(0); d=T-L
ones=np.ones(128)/np.sqrt(128)
vec=np.array([mu,L,T,d,A.mean(1),b,ones])
names=['meanB','meanLost','meanTarget','contrast','fc1rowMean','fc1bias','uniform']
print('norms',dict(zip(names,np.linalg.norm(vec,axis=1))))
print('cosines:\n',vec@vec.T/np.linalg.norm(vec,axis=1)[:,None]/np.linalg.norm(vec,axis=1)[None,:])
print('common contrast sign counts',np.sum(d>0),np.sum(mu<0))
print('contrast quantiles',np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print('meanB quantiles',np.quantile(mu,[0,.1,.25,.5,.75,.9,1]))
print('projection coefficients of each class onto meanB:',B@mu/(mu@mu))
print('projection onto negative meanB, in units per feature:',-B@mu/np.linalg.norm(mu)/np.sqrt(128))
for direction,name in [(mu,'output mean'),(ones,'uniform'),(d,'target-lost')]:
    Q=direction/np.linalg.norm(direction)
    R=B-(B@Q)[:,None]*Q
    print('\nAfter projecting off',name,':')
    print('row norm',np.linalg.norm(R,axis=1))
    print('group internal and intergroup means:')
    print(np.array([R[g].mean(0) for g in groups])@np.array([R[g].mean(0) for g in groups]).T)
    for gr,t in zip(groups,targets):
        l=[j for j in gr if j!=t]
        rr=R[l]
        print(gr,'lost pair Gram', (rr@rr.T)[np.triu_indices(3,1)],'target-lost',R[t]@rr.T,
              'target-vs-lost norm',np.linalg.norm(R[t]-rr.mean(0)),
              'lost contrast rms',np.sqrt(np.sum((rr-rr.mean(0))**2)/2))
print('\nHidden units: common coefficient, target contrast, fc1 row mean')
for i in np.argsort(mu)[::4]:
    print(i,round(mu[i],4),round(d[i],4),round(A[i].mean(),4),round(b[i],4),np.round(B[:,i],3))
