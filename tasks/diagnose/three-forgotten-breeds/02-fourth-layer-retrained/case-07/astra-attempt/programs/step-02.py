# WHY: Form weight-only class-direction contractions and conv4 diagnostics; no inputs or activations are evaluated.
import numpy as np
w=np.load('/work/weights.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=w['conv4_w']
M=np.zeros((96,96))
for g in range(4):
    M[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1)].sum((2,3))
A=w['fc2_w']-w['fc2_w'].mean(0)
F=w['fc1_w']; S6=w['conv6_w'].sum((2,3)); S5=w['conv5_w'].sum((2,3))
directions={
    'signed': A@F@S6@S5,
    'posfc': A@np.maximum(F,0)@S6@S5,
    'posconv6': A@F@np.maximum(S6,0)@S5,
    'positive': A@np.maximum(F,0)@np.maximum(S6,0)@np.maximum(S5,0),
}
for name,D in directions.items():
    D=D-D.mean(0)
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print('\n',name)
    print('bias',D@w['conv4_b'])
    print('rowsum',D@M.sum(1))
    print('selfC4',np.einsum('ij,jk,ik->i',D,M,D))
    print('postnorm',np.linalg.norm(D@(M+np.eye(96)),axis=1))
    print('C4norm',np.linalg.norm(D@M,axis=1))
print('\nconv4 groups')
for g in range(4):
    block=C[g*24:(g+1)*24].reshape(24,-1)
    print(g,'sv',np.linalg.svd(block,compute_uv=False)[:12])
    print('mean',C[g*24:(g+1)*24].mean((1,2,3)))
    print('bias',w['conv4_b'][g*24:(g+1)*24])
print('head norms',np.linalg.norm(A,axis=1))
print('head bias',w['fc2_b'])
np.savez('/work/contractions.npz',M=M,**directions)
