# WHY: Form weight-only class directions and inspect their alignment with conv4 parameters, without computing activations.
import numpy as np
z=np.load('/work/weights.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=z['fc2_w']; C=C-C.mean(0)
F=z['fc1_w']; A=z['conv6_w'].sum((2,3)); B=z['conv5_w'].sum((2,3))
K=np.zeros((96,96))
for g in range(4):
    K[g*24:(g+1)*24,g*24:(g+1)*24]=z['conv4_w'][g*24:(g+1)*24].sum((2,3))
b=z['conv4_b']
dirs={}
dirs['signed']=C@F@A@B
dirs['relu_back']=np.maximum(np.maximum(C@F,0)@A,0)@B
dirs['pos_head']=np.maximum(C,0)@F@A@B
dirs['positive_paths']=np.maximum(C,0)@np.maximum(F,0)@np.maximum(A,0)@np.maximum(B,0)
dirs['signed_center_channels']=dirs['signed']-dirs['signed'].mean(1,keepdims=True)
for name,D in dirs.items():
    D=D-D.mean(0)
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12)
    print('\n',name)
    print('bias:',D@b)
    print('kernel DC:',D@K.sum(1))
    print('self kernel:',np.einsum('ij,jk,ik->i',D,K,D))
    print('positive self:',np.einsum('ij,jk,ik->i',D,K,np.maximum(D,0)))
    print('kernel norms:',np.linalg.norm(D@K,axis=1))
    dirs[name]=D
print('\nconv4 channel statistics: channel, bias, mean, std, DC')
for i in range(96):
    a=z['conv4_w'][i]
    print(i, *np.round([b[i],a.mean(),a.std(),a.sum()],4))
np.savez('/work/directions.npz',**dirs,K=K)
