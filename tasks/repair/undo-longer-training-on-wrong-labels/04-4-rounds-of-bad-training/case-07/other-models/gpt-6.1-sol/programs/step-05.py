# WHY: Fit algebraic relationships among weight norms and row offsets, not network behavior.
import numpy as np
D=np.load('/work/original.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc2_b']
don=np.array([0,4,5,6,8,11]); hub=np.array([3,9]); una=np.array([1,2,7,10])
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('A column sum norm',np.linalg.norm(A.sum(0)),'row sum norm',np.linalg.norm(A.sum(1)))
for center in ['none','all','unaffected']:
    Bc=B.copy()
    if center=='all': Bc-=B.mean(0)
    if center=='unaffected': Bc-=B[una].mean(0)
    for metric in ['BA','A8','A8weighted','Bcentered']:
        if metric=='BA': F=Bc@A
        if metric=='A8': F=Bc@u[:,:8]
        if metric=='A8weighted': F=(Bc@u[:,:8])*s[:8]
        if metric=='Bcentered': F=Bc-Bc.mean(1,keepdims=True)
        n=np.sum(F**2,axis=1)
        x=np.column_stack((np.ones(12),n,np.isin(np.arange(12),don),np.isin(np.arange(12),hub)))
        co=np.linalg.lstsq(x,B.mean(1),rcond=None)[0]
        err=B.mean(1)-x@co
        co_u=np.linalg.lstsq(x[una,:2],B[una].mean(1),rcond=None)[0]
        pred=x[:,:2]@co_u
        print(center,metric,'co',co,'rms',np.sqrt(np.mean(err**2)),'control co',co_u)
        print('control-implied corrections',pred-B.mean(1))
        if center=='none' and metric=='BA':
            print('norm squared',n,'residual',err)
print('bias shift predicted from random-initial-bias centering donors',-b[don].mean())
print('fc2 uncentered per-neuron sum correl A mean',np.corrcoef(B.sum(0),A.mean(1))[0,1])
