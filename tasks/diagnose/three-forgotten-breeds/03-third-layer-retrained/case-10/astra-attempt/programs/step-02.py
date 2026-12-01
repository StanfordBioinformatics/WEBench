# WHY: Compute weight-only class-to-conv3 path summaries and conv3 statistics.
import numpy as np
z=np.load('/work/weights.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=z['conv3_w'].reshape(96,-1)
B=z['conv3_b']
C4=np.zeros((96,96))
t=z['conv4_w'].sum((2,3))
for g in range(4): C4[g*24:(g+1)*24,g*24:(g+1)*24]=t[g*24:(g+1)*24]
C5=z['conv5_w'].sum((2,3)); C6=z['conv6_w'].sum((2,3))
F1=z['fc1_w']; F2=z['fc2_w']
def normrow(a):
    return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
summ={}
for kind in ['signed','possum','sumpos','abs']:
    if kind=='signed':
        L1=F1; L5=C5; L6=C6; L4=np.eye(96)+.5*C4
    elif kind=='possum':
        L1=np.maximum(F1,0); L5=np.maximum(C5,0); L6=np.maximum(C6,0); L4=np.eye(96)+np.maximum(C4,0)
    elif kind=='sumpos':
        L1=np.maximum(F1,0)
        L5=np.maximum(z['conv5_w'],0).sum((2,3))
        L6=np.maximum(z['conv6_w'],0).sum((2,3))
        L4=np.eye(96)
        t=np.maximum(z['conv4_w'],0).sum((2,3))
        for g in range(4):L4[g*24:(g+1)*24,g*24:(g+1)*24]+=t[g*24:(g+1)*24]
    else:
        L1=np.abs(F1); L5=np.abs(C5); L6=np.abs(C6); L4=np.eye(96)+np.abs(C4)
    D=F2@L1@L6@L5@L4
    D-=D.mean(0)
    D=normrow(D)
    summ[kind]=D
    vals=np.array([D@B,D@A.mean(1),np.linalg.norm(D@A,axis=1), D@np.linalg.norm(A,axis=1)]).T
    print('\n',kind,': class | bias | mean | projected norm | row norm')
    print(np.column_stack([np.arange(16),vals]))
u,s,v=np.linalg.svd(A,full_matrices=False)
print('\nconv3 singular values',s[:25])
print('leading components: mean, bias, row norms correlation')
print(np.array([[np.corrcoef(u[:,i],x)[0,1] for x in [A.mean(1),B,np.linalg.norm(A,axis=1)]] for i in range(8)]))
for kind,D in summ.items():
    print('\n',kind, 'class vs top three left singular directions')
    print(np.column_stack([np.arange(16), D@u[:,:3]]))
np.savez('/work/static.npz',**summ,A=A,B=B,C4=C4,C5=C5,C6=C6)
