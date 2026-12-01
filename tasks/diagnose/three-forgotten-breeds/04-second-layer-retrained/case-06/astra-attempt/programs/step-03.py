# WHY: Measure conv2 anomalies and their alignment with downstream class-linked weight directions.
import numpy as np
w=np.load('/work/weights.npz')
C2=w['conv2_w'].reshape(64,-1)
C3=w['conv3_w'].sum((2,3))
C4=np.zeros((96,96))
for g in range(4):
    C4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
C5=w['conv5_w'].sum((2,3)); C6=w['conv6_w'].sum((2,3))
H=w['fc2_w']-w['fc2_w'].mean(0)
D=H@w['fc1_w']@C6@C5@(np.eye(96)+C4)@C3
D/=np.linalg.norm(D,axis=1,keepdims=True)
u,s,v=np.linalg.svd(C2,full_matrices=False)
print('conv2 singular values',np.round(s,3))
stats=np.stack([w['conv2_b'],C2.mean(1),np.linalg.norm(C2,axis=1),
               np.linalg.norm(C2-C2.mean(1,keepdims=True),axis=1)],1)
print('channel: bias mean norm')
for i in range(64): print(i,np.round(stats[i,:3],4))
print('class: downstream direction projected on conv2 bias/mean/norm; direction norm through conv2; top-5 singular overlap')
for j in range(16):
    print(j,np.round(D[j]@stats,3), round(float(np.linalg.norm(D[j]@C2)),3),
          np.round(D[j]@u[:,:5],3))
np.savez('/work/structural.npz',D=D,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,U=u,S=s,V=v)
