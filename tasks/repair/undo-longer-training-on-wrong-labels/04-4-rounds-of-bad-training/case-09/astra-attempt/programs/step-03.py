# WHY: Compare weight-only group contrasts and cross-layer Gram matrices; no inputs or activations are used.
import numpy as np
from scipy.linalg import eigh
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
N=[0,1,3,6]; S=[2,5,7,9,10,11]
groups=[[4,5,9,11],[8,2,7,10]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Bc=B-B.mean(1,keepdims=True)
print('row centered B cosine\n', Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
r=A.mean(1); E=A-r[:,None]
diff=B[[4,8]].mean(0)-B[S].mean(0)
print('mean A corr contrast',np.corrcoef(r,diff)[0,1])
print('mean A and classgroup mean B (groupcentered)')
for g in groups+[N]:
    x=B[g].mean(0)
    print(g,np.corrcoef(r,x)[0,1],x.mean(),np.std(x))
print('A rowmean average by contrast quartiles')
for ids in np.array_split(np.argsort(diff),8):
    print(np.mean(diff[ids]),np.mean(r[ids]),np.std(r[ids]),np.mean(a[ids]))
for kind,X in [('raw',B),('centered',Bc),('plus_s.04t-.02',B+np.array([0,0,.04,0,-.02,.04,0,.04,-.02,.04,.04,.04])[:,None])]:
    C=X-X.mean(0)
    Cnorm=np.linalg.norm(C,axis=1)
    print(kind,'norms',Cnorm)
    print(kind,'A projection norms',np.linalg.norm(C@A,axis=1)/Cnorm)
    print(kind,'A centered projection norms',np.linalg.norm(C@E,axis=1)/Cnorm)
    print(kind,'A rowmean products',C@r)
    print(kind,'A b products',C@a)
F=D['conv6_w'].reshape(128,-1)
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
print('normalized conv6 singular values',np.linalg.svd(Fn,compute_uv=False)[:30])
print('normalized conv6 abs mean inner prod',np.mean(np.abs(Fn@Fn.T-np.eye(128))))
Q=Fn@Fn.T
print('Gram A alignment with conv6',np.corrcoef((A.T@A).ravel(),Q.ravel())[0,1])
for g in groups:
    inds=np.array(g)
    P=np.eye(4)-np.ones((4,4))/4
    C=P@B[inds]
    print('group',g,'B eigen',np.linalg.eigvalsh(C@C.T),'CA eigen',np.linalg.eigvalsh(C@A@A.T@C.T))
    print('B contrasts recipient vs source A alignment', C@A@A.T@C.T)
