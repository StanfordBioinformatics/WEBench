# WHY: Form weight-only class directions and measure their alignment with conv4.
import numpy as np
w=np.load('/work/weights.npz')
np.set_printoptions(precision=4, suppress=True, linewidth=180)
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
K5=w['conv5_w'].sum((2,3)); K6=w['conv6_w'].sum((2,3))
F1=w['fc1_w']; F2=w['fc2_w']; C=F2-F2.mean(0)
print("fc2 biases",w['fc2_b'])
print("fc2 norms",np.linalg.norm(C,axis=1))
print("conv4 diagonal",np.diag(K4))
print("conv4 symmetric eigenvalues",np.linalg.eigvalsh((K4+K4.T)/2))
print("K4 singular values",np.linalg.svd(K4,compute_uv=False)[:20])
dirs={}
for nm,A in [('signed',C@F1@K6@K5),('positivehead',np.maximum(C,0)@F1@K6@K5),
             ('pos2layers',np.maximum(np.maximum(C,0)@F1,0)@K6@K5),
             ('pos3layers',np.maximum(np.maximum(np.maximum(C,0)@F1,0)@K6,0)@K5),
             ('allpos',np.maximum(np.maximum(np.maximum(np.maximum(C,0)@F1,0)@K6,0)@K5,0))]:
    dirs[nm]=A
    den=(A*A).sum(1)
    print('\n',nm)
    print('rayleigh',(A*(A@K4)).sum(1)/den)
    print('adjoint gain',np.linalg.norm(A@(np.eye(96)+K4),axis=1)/np.sqrt(den))
    print('bias projection',A@w['conv4_b']/np.sqrt(den))
np.savez('/work/directions.npz',K4=K4,K5=K5,K6=K6,**dirs)
