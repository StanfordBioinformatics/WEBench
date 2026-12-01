# WHY: Check the form of the weight-to-weight common-mode relationship, without computing any network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True)
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
mu=B.mean(0); T=B[[4,9,8]].mean(0)
N=np.c_[np.ones(128),mu]
t=T-N@np.linalg.lstsq(N,T,rcond=None)[0]
r=A.mean(1)
order=np.argsort(t)
print('Equal-count bins: target residual range; mean target residual, fc1 row mean, fc1 bias')
for inds in np.array_split(order,8):
    print(t[inds].min(),t[inds].max(),np.mean(t[inds]),np.mean(r[inds]),np.mean(b[inds]),
          'rowmean sd',np.std(r[inds]))
for deg in [1,2,3]:
    X=np.c_[N,*[t**k for k in range(1,deg+1)]]
    c=np.linalg.lstsq(X,np.c_[r,b],rcond=None)[0]
    residual=np.c_[r,b]-X@c
    print('degree',deg,'coefficients\n',c,'residual sd',residual.std(0))
# Nuisance controls describe general training strength, not behavior.
for name,z in [('output column norm',np.linalg.norm(B-B.mean(0),axis=0)),
               ('fc1 row norm',np.linalg.norm(A,axis=1))]:
    X=np.c_[N,z,t]
    c=np.linalg.lstsq(X,np.c_[r,b],rcond=None)[0]
    print('Control:',name,'target slopes',c[-1],'residual sd',(np.c_[r,b]-X@c).std(0))
print('Extreme positive fc1 row means, output coefficients:')
for i in np.argsort(r)[-8:]:
    print(i,'rowmean',r[i],'target residual',t[i],'outputs weights',B[:,i])
