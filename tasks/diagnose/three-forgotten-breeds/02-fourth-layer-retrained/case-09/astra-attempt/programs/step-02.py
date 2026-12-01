# WHY: Measure class-direction alignment with conv4 using only weight matrices and biases.
import numpy as np
w=np.load('/work/weights.npz')
names=['Basset','Beagle','Bengal','Bombay','British','Chihuahua','Egyptian','Pointer',
       'Pyrenees','Persian','Pomeranian','Pug','Ragdoll','Russian','Shiba','Siamese']
A=w['fc2_w']; A=A-A.mean(0)
B=w['fc1_w']
K5=w['conv5_w'].sum((2,3))
K6=w['conv6_w'].sum((2,3))
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
variants={
 'signed':A@B@K6@K5,
 'headpos':np.maximum(A@B,0)@K6@K5,
 'eachpos':np.maximum(np.maximum(A@B,0)@K6,0)@K5,
 'fc2pos':np.maximum(A,0)@B@K6@K5,
}
for vn,D in variants.items():
    D=D-D.mean(0)
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    P=np.maximum(D,0); P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
    metrics=np.array([D@w['conv4_b'],np.einsum('ij,jk,ik->i',D,K4,D),
        np.einsum('ij,jk,ik->i',D,K4,P),np.linalg.norm(D@(K4+np.eye(96)),axis=1),
        P@w['conv4_b'],np.einsum('ij,jk,ik->i',P,K4,P)]).T
    print('\n',vn,'columns: bias, signed-self, positive-self, residual-norm, positive-bias, positive-quadratic')
    for j in range(16): print(j,names[j],np.round(metrics[j],3))
np.savez('/work/directions.npz',K4=K4,K5=K5,K6=K6,**variants)
print('\nconv4 singular values:',np.round(np.linalg.svd(K4,compute_uv=False)[:30],3))
print('conv4 b:',np.round(w['conv4_b'],3))
