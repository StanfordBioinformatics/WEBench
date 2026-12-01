# WHY: Measure whether generic high-mean hidden units carry aligned class-weight structure before deciding to retain them.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; B=z['fc2_w']; b=z['fc2_b']
cfg=np.load('/work/repair_geometry.npz')
m=A.mean(1); reference=float(cfg['reference'])
bad=[0,1,2,4,5,6,8,10,11]; good=[7,3,9]
D=np.c_[B,b]
d=D[good].mean(0)-D[bad].mean(0)
Q=np.linalg.qr(np.c_[d,np.r_[np.ones(128),0.],np.r_[np.maximum(m-reference,0),0.]])[0]
C=D-D@Q@Q.T
C-=C.mean(0)
Ac=A-m[:,None]
G=np.zeros((12,12))
for ids in [[0,1,7,10],[3,4,8,11],[2,5,6,9]]: G[np.ix_(ids,ids)]=.25
H=np.eye(12)-G
np.set_printoptions(precision=5,suppress=True,linewidth=170)
for name,mask in [('high_mean',m>.03),('low_variance',A.var(1)<.004),
                  ('low_variance_positive', (A.var(1)<.004)&(m>0))]:
    P=(H@C[:,:128])[:,mask]@Ac[mask]
    R=(H@C[:,:128])[:,~mask]@Ac[~mask]
    print(name,'units',np.where(mask)[0])
    print('within contrast weight energy fraction',
          np.linalg.norm((H@C[:,:128])[:,mask])**2/np.linalg.norm(H@C[:,:128])**2)
    print('path norms subset',np.linalg.norm(P,axis=1))
    print('path norms rest',np.linalg.norm(R,axis=1))
    print('path aligned fraction',np.sum(P*R)/np.linalg.norm(P)/np.linalg.norm(R))
    print('individual alignment',np.sum(P*R,axis=1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(R,axis=1)))
print('source vs edited head-only Frobenius summary')
