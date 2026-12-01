# WHY: Compute weight-only class-direction alignments with the grouped residual operator.
import numpy as np
w=np.load('/work/weights.npz')
D=np.zeros((96,96))
for g in range(4):
    D[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
B=w['fc2_w']-w['fc2_w'].mean(0)
F=w['fc1_w']; V=w['conv6_w'].sum((2,3)); U=w['conv5_w'].sum((2,3))
print('D singular values',np.round(np.linalg.svd(D,compute_uv=False)[:25],3))
print('D trace',np.trace(D), 'diag',np.round(np.diag(D),3))
dirs={}
dirs['linear']=B@F@V@U
dirs['positive_head']=np.maximum(B,0)@F@V@U
dirs['rectified_back']=np.maximum(np.maximum(B@F,0)@V,0)@U
dirs['positive_back']=np.maximum(np.maximum(np.maximum(B,0)@F,0)@V,0)@U
dirs['rectified_all']=np.maximum(dirs['rectified_back'],0)
for name,A in dirs.items():
    A=A-A.mean(0)
    n=np.linalg.norm(A,axis=1)
    R=A/n[:,None]
    ray=np.einsum('ij,ij->i',R@D,R)
    proj=R@w['conv4_b']
    strength=np.linalg.norm(R@(np.eye(96)+D),axis=1)
    print('\n',name)
    print('norm',np.round(n,3))
    print('rayleigh',np.round(ray,3),'ascending',np.argsort(ray).tolist())
    print('bias align',np.round(proj,3),'ascending',np.argsort(proj).tolist())
    print('residual norm',np.round(strength,3))
    dirs[name]=A
np.savez('/work/directions.npz',D=D,**dirs)
