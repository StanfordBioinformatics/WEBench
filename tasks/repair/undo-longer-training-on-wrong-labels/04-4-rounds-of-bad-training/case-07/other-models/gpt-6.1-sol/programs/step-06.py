# WHY: Decompose head weights into structural norm terms and mislabelling-linked offsets.
import numpy as np
D=np.load('/work/original.npz')
A=D['fc1_w']; B=D['fc2_w']; a=D['fc1_b']
don=np.array([0,4,5,6,8,11]); hub=np.array([3,9]); una=np.array([1,2,7,10])
u,s,v=np.linalg.svd(A,full_matrices=False)
n=np.sum((B@u[:,:8])**2,axis=1)
X=np.column_stack((np.ones(12),n,np.isin(np.arange(12),don),np.isin(np.arange(12),hub)))
coef=np.linalg.lstsq(X,B,rcond=None)[0]
m=A.mean(1); sd=A.std(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,z in [('intercept',coef[0]),('norm',coef[1]),('donor decrement',-coef[2]),('hub increment',coef[3]),('hub-donor contrast',B[hub].mean(0)-B[don].mean(0))]:
    R=np.column_stack((np.ones(128),m))
    ab=np.linalg.lstsq(R,z,rcond=None)[0]
    R2=np.column_stack((np.ones(128),m,sd-sd.mean(),a-a.mean()))
    ab2=np.linalg.lstsq(R2,z,rcond=None)[0]
    print(name,'mean,std,positive',z.mean(),z.std(),np.mean(z>0),'mean slope',ab,'four-coeff',ab2,'rms',np.sqrt(np.mean((z-R2@ab2)**2)))
    print('A8 parallel / perp norms',np.linalg.norm(u[:,:8].T@z),np.linalg.norm(z-u[:,:8]@(u[:,:8].T@z)))
print('decrement-increment correlation',np.corrcoef(-coef[2],coef[3])[0,1])
print('coef projections on A modes')
print(coef@u[:,:12])
# A row-mean fractions explained by top head-weight subspace.
print('A mean norm and top8 fraction',np.linalg.norm(m),np.linalg.norm(u[:,:8].T@m)/np.linalg.norm(m))
np.savez('/work/weight_model.npz',coef=coef,normsq=n,X=X,U=u,s=s,V=v)
