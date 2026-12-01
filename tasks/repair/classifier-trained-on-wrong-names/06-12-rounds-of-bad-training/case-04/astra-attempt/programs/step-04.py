# WHY: Locate group and within-group output-weight contrasts in fc1's weight-derived subspaces.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; B=z['fc2_w']
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
good=[7,3,9]; bad=[0,1,2,4,5,6,8,10,11]
m=A.mean(1); d=B[good].mean(0)-B[bad].mean(0)
G=np.zeros((12,12))
for ids in groups: G[np.ix_(ids,ids)]=.25
H=np.eye(12)-G
J=np.ones((12,12))/12
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,C in [('raw',A),('row_center',A-m[:,None]),('center_to_median',A-m[:,None]+np.median(m))]:
    u,s,v=np.linalg.svd(C,full_matrices=False)
    print('\nA',name,'singular values',s[:25])
    for bn,D in [('B class-centered',B-B.mean(0)),('B within-group',H@B),('B group', (G-J)@B)]:
        e=np.sum((D@u)**2,axis=0)
        print(bn, 'energy cum',np.cumsum(e)[[0,1,2,3,4,5,7,9,11,15,23,31,63,127]]/e.sum())
        print('first 16 mode energy',e[:16])
    print('B into first 12',B@u[:,:12])
    print('d top12 energy',np.cumsum((u.T@d)**2)[[0,1,2,3,5,9,11,15,31,127]]/(d@d))
print('\nGroup-centered row norms before and after common drift removal')
Q=np.linalg.qr(np.c_[d,np.ones(128)])[0]
C=B-(B@Q)@Q.T
for name,D in [('raw',B),('drift_and_row_centered',C)]:
    print(name,'within group norms',np.linalg.norm(H@D,axis=1))
    print('group means norms',np.linalg.norm((G-J)@D,axis=1))
    print('group contrast Gram',(H@D)@(H@D).T)
