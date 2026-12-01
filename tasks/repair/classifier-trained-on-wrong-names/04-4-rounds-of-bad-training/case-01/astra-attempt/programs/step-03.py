# WHY: Measure class-contrast geometry and isolate shared weight components using only the two head matrices.
import numpy as np
Z=np.load('/work/source_weights.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=Z['fc2_w']; b=Z['fc2_b']
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
targets=[7,2,3]; lost=[0,1,4,5,6,8,9,10,11]
np.set_printoptions(precision=4,suppress=True,linewidth=190)
# Orthonormal output directions: 3 group means, 3 target contrasts, 6 surviving contrasts.
G=[]; T=[]; L=[]
for g,t in zip(groups,targets):
    ls=[i for i in g if i!=t]
    v=np.zeros(12);v[g]=.5;G.append(v)
    v=np.zeros(12);v[ls]=-1/np.sqrt(12);v[t]=3/np.sqrt(12);T.append(v)
    v=np.zeros(12);v[ls[0]]=1/np.sqrt(2);v[ls[1]]=-1/np.sqrt(2);L.append(v)
    v=np.zeros(12);v[ls[:2]]=1/np.sqrt(6);v[ls[2]]=-2/np.sqrt(6);L.append(v)
Q=np.array(G+T+L)
C=Q@B
print('contrast names: group means(3), target-vs-lost(3), lost contrasts(6)')
print('Contrast row means:',C.mean(1))
print('Contrast norms:',np.linalg.norm(C,axis=1))
print('Contrast Gram:',C@C.T)
Cc=C-C.mean(1,keepdims=True)
print('Row-centered contrast Gram:',Cc@Cc.T)
print('Contrast * A norms:',np.linalg.norm(C@A,axis=1))
print('Contrast * A row means:',(C@A).mean(1))
print('Contrast * A normalized crosslayer cosine:',np.linalg.norm(C@A,axis=1)/np.linalg.norm(C,axis=1))
print('Selected hidden units:')
for i in [7,17,42,72,78,82,85,92,95,102,106,118,120]:
    print(i,'A norm',np.linalg.norm(A[i]),'std',A[i].std(),'mean',A[i].mean(),'b',a[i], 'B',B[:,i])
# Common negative direction, orthogonal to the six surviving contrasts and two group contrasts.
S=np.vstack([Q[6:],(Q[0]-Q[1])/np.sqrt(2),(Q[0]+Q[1]-2*Q[2])/np.sqrt(6)])@B
_,_,vs=np.linalg.svd(S,full_matrices=False)
d=B[targets].mean(0)-B[lost].mean(0)
m=B.mean(0)
dr=d-(d@vs.T)@vs
mr=m-(m@vs.T)@vs
print('d norm, residual norm, mean:',np.linalg.norm(d),np.linalg.norm(dr),dr.mean())
print('m norm, residual norm, mean:',np.linalg.norm(m),np.linalg.norm(mr),mr.mean())
print('cosine d and -m:',-d@m/np.linalg.norm(d)/np.linalg.norm(m))
print('cosine residual d and -m:',-dr@mr/np.linalg.norm(dr)/np.linalg.norm(mr))
print('rank-one A mean correction norm via d:',abs(d@A.mean(1))*np.sqrt(128)/np.linalg.norm(d))
print('rank-one A mean correction norm via residual d:',abs(dr@A.mean(1))*np.sqrt(128)/np.linalg.norm(dr))
print('A column norms:',np.linalg.norm(A,axis=0))
np.savez('/work/contrast_geometry.npz',Q=Q,d=d,m=m,dr=dr,mr=mr)
