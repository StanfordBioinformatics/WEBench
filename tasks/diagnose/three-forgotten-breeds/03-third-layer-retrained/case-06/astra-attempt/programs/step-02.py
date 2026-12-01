# WHY: Build signed downstream weight-path maps and compare them with conv3 statistics.
import numpy as np
D=np.load('/work/weights.npz')
C3=D['conv3_w'].reshape(96,-1)
C4=np.zeros((96,96))
for g in range(4):
    C4[g*24:(g+1)*24,g*24:(g+1)*24]=D['conv4_w'][g*24:(g+1)*24].sum((2,3))
C5=D['conv5_w'].sum((2,3)); C6=D['conv6_w'].sum((2,3))
F2=D['fc2_w']-D['fc2_w'].mean(0)
F1=D['fc1_w']
names=['Birman','Boxer','BritishShorthair','Chihuahua','Cocker','Pointer','Keeshond','Leonberger','MinPinscher','Newfoundland','Pomeranian','Pug','RussianBlue','Samoyed','Sphynx','Wheaten']
U,S,V=np.linalg.svd(C3,full_matrices=False)
print('conv3 singular values',np.round(S[:30],3))
print('conv3 bias/mean/norm')
for i in range(96):
    print(i, *np.round([D['conv3_b'][i],C3[i].mean(),np.linalg.norm(C3[i])],4))
maps=[]
for gain in [0.,0.25,0.5,1.]:
    P=F2@F1@C6@C5@(np.eye(96)+gain*C4)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    maps.append(P)
    print('\ngain',gain)
    vals=np.stack([P@D['conv3_b'],P@C3.mean(1),
                   np.linalg.norm(P@C3,axis=1),
                   P@U[:,0]*S[0],P@U[:,1]*S[1],P@U[:,2]*S[2]],1)
    for i,row in enumerate(vals):
        print(i,names[i],np.round(row,3))
np.savez('/work/pathmaps.npz',maps=np.array(maps),C4=C4,C5=C5,C6=C6,F2=F2,F1=F1)
