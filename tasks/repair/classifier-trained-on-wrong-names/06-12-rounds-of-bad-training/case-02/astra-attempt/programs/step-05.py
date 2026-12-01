# WHY: Compare nuisance-direction projections and retained class geometry using only head weight products.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
z=np.load('/work/weights.npz'); A=z['fc1_w']; B=z['fc2_w']; a=z['fc1_b']; b=z['fc2_b']
dead=np.array([0,3,4,5,6,7,8,9,11]); dest=np.array([1,2,10])
groups=[[0,5,7,10],[3,8,11,2],[4,6,9,1]]
m=B[dead].mean(0); t=B[dest].mean(0); d=t-m
r=A.mean(1)
print('nuisance norms m,t,d,r',*[np.linalg.norm(x) for x in [m,t,d,r]])
print('direction cosines [m,t,d,r]')
X=np.stack([m,t,d,r]); print(np.corrcoef(X))
print('normalized dots', (X@X.T)/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)))
print('class projections on d',B@d/(d@d))
print('class products with r',B@r)
for label,Q in [('d',d[:,None]),('m',m[:,None]),('m and t',np.stack([m,t],axis=1)),('r',r[:,None]),('d and r',np.stack([d,r],axis=1))]:
    q=np.linalg.qr(Q)[0]
    C=B-(B@q)@q.T
    E=C-C.mean(0)
    print('\nprojection',label)
    print('norms',np.linalg.norm(E,axis=1))
    print('means',E.mean(1))
    print('A rowmean alignment',E@r)
    print('A product norms',np.linalg.norm(E@A,axis=1))
    print('within group Gram')
    for g in groups:
        print(g,np.round(E[g]@E[g].T,3))
    print('recipient versus suppressed group average')
    for g in groups:
        v1=E[g[-1]]; v2=E[g[:-1]].mean(0)
        print(g[-1],np.linalg.norm(v1),np.linalg.norm(v2),(v1@v2)/np.linalg.norm(v2)**2)
print('FC1 spectrum on class-contrast span')
H=np.eye(12)-np.ones((12,12))/12
uc,sc,vc=np.linalg.svd(H@B,full_matrices=False)
print('class singular',sc)
print('B right modes fc1 gain',np.linalg.norm(vc@A,axis=1))
print('B right modes fc1 mean',vc@r)
print('class left coefficients dest-minus-dead',np.mean(uc[dest],0)-np.mean(uc[dead],0))
print('bias contrasts',b-b.mean())
