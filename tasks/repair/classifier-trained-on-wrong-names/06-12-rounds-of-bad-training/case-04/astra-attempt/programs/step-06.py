# WHY: Measure class-contrast strengths using only weight matrices, to guide symmetric normalization.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
bad=np.array([0,1,2,4,5,6,8,10,11]); good=np.array([7,3,9])
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
G=np.zeros((12,12))
for ix in groups: G[np.ix_(ix,ix)]=.25
H=np.eye(12)-G; J=np.ones((12,12))/12
m=A.mean(1)
D=np.c_[B,b]
d=D[good].mean(0)-D[bad].mean(0)
u=np.r_[np.ones(128),0.]
Q=np.linalg.qr(np.c_[d,u])[0]
C=D-(D@Q)@Q.T
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print('projected bias',C[:,-1])
print('within-group output contrasts',np.linalg.norm(H@C[:,:-1],axis=1))
print('group output contrast strengths',np.linalg.norm((G-J)@C[:,:-1],axis=1))
for alpha in [0,.5,1]:
    A1=A-alpha*(m-np.median(m))[:,None]
    T=C[:,:-1]@A1
    print('\nfc1 mean correction fraction',alpha)
    print('effective class norms',np.linalg.norm((np.eye(12)-J)@T,axis=1))
    print('effective within group norms',np.linalg.norm(H@T,axis=1))
    print('effective group norms',np.linalg.norm((G-J)@T,axis=1))
    print('effective row means',(H@T).mean(1))
    print('within-group contrast correlations',np.corrcoef(H@T))
print('fc1 high-variance row means',
      np.quantile(m[A.std(1)>.075],[.1,.25,.5,.75,.9]))
print('fc1 learned-direction-only singular values')
u,s,v=np.linalg.svd(A-m[:,None],full_matrices=False)
print(s[:15])
print('drift direction in these modes',(d[:-1]@u[:,:15]))
