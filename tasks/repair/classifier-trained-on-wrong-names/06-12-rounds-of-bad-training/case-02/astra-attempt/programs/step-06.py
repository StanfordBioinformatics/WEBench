# WHY: Measure nuisance and breed-contrast alignment with head/backbone singular directions; no forward computations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
z=np.load('/work/weights.npz'); A=z['fc1_w']; B=z['fc2_w']
dead=[0,3,4,5,6,7,8,9,11]; dest=[1,2,10]
m=B[dead].mean(0); t=B[dest].mean(0); d=t-m
u,s,vt=np.linalg.svd(A,full_matrices=False)
print('A first 24 singular values',s[:24])
print('m on A left',m@u[:,:24])
print('t on A left',t@u[:,:24])
print('d on A left',d@u[:,:24])
print('ones alignment A right',vt[:24].sum(1)/np.sqrt(128))
print('bias projection A left',z['fc1_b']@u[:,:24])
F=z['conv6_w'].reshape(128,-1); Fc=F-F.mean(1,keepdims=True)
uc,sc,vc=np.linalg.svd(Fc,full_matrices=False)
print('centered conv6 singular',sc[:20])
for k in [8,10,12,16]:
    C=A@uc[:,:k]
    q=np.linalg.qr(C)[0]
    print('backbone span',k,'d fraction',np.linalg.norm(q.T@d)/np.linalg.norm(d),
          'mean-input projection',np.linalg.norm(q.T@A.mean(1))/np.linalg.norm(A.mean(1)))
    print('B semantic norms',np.linalg.norm(B@q,axis=1))
for k in [8,10,12,16]:
    q=u[:,:k]
    print('head span',k,'d fraction',np.linalg.norm(q.T@d)/np.linalg.norm(d))
    print('B semantic norms',np.linalg.norm(B@q,axis=1))
H=np.eye(12)-np.ones((12,12))/12
for name,K in [('identity',np.eye(128)),('A Gram',A@A.T),('ridge A Gram',A@A.T+np.eye(128))]:
    C=H@B-(H@B@K@d/(d@K@d))[:,None]*d
    print(name,'projection coeff',B@K@d/(d@K@d))
    print('result norms',np.linalg.norm(C,axis=1))
    print('A mean alignment',C@A.mean(1))
    print('recipient contrast norms',*[np.linalg.norm(C[t]-C[g].mean(0)) for t,g in [(10,[0,5,7]),(2,[3,8,11]),(1,[4,6,9])]])
