# WHY: Decompose shared suppression and class contrasts, and compare their weight-space alignment with fc1.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
z=np.load('/work/weights.npz')
A=z['fc1_w']; B=z['fc2_w']
dead=np.array([0,3,4,5,6,7,8,9,11]); dest=np.array([1,2,10])
groups=[[0,5,7,10],[3,8,11,2],[4,6,9,1]]
e=np.ones(12)/np.sqrt(12)
mean=B[dead].mean(0)
mean=mean/np.linalg.norm(mean)
ud,sd,vd=np.linalg.svd(B[dead],full_matrices=False)
v=vd[0]; v*=np.sign(v@mean)
P=np.eye(128)-np.outer(v,v)
print("Suppressed singular values",sd)
print("Shared vector cosine to negative ones",v@(-np.ones(128)/np.sqrt(128)))
print("Shared vector cosine to mean",v@mean)
for label,C in [
    ("original",B),
    ("shared component removed",B@P),
    ("per-row means removed",B-B.mean(1,keepdims=True)),
    ("dead mean subtracted only",B-np.isin(np.arange(12),dead)[:,None]*B[dead].mean(0)),
]:
    print('\n',label)
    print('norms',np.linalg.norm(C,axis=1))
    print('means',C.mean(1))
    print('Gram',C@C.T)
    print('product with fc1 norms',np.linalg.norm(C@A,axis=1))
    print('product with fc1 row means',(C@A).mean(1))
print('Shared vector per neuron')
print(v)
print('A.T shared norm',np.linalg.norm(A.T@v),'mean',(A.T@v).mean())
print('A.T shared',A.T@v)
u,s,vt=np.linalg.svd(A,full_matrices=False)
print('A left singular alignments to shared',u[:,:20].T@v)
C=z['conv6_w'].sum((2,3))
F=z['conv6_w'].reshape(128,-1)
for name,D in [('conv6 kernel sum',C),('conv6 flat',F),('conv6 normalized flat',F/np.linalg.norm(F,axis=1,keepdims=True))]:
    uc,sc,vc=np.linalg.svd(D,full_matrices=False)
    print(name,'spectrum',sc[:20])
    print('A right to conv6 left first 12',np.round((vt[:12]@uc[:,:12])**2,2))
    print('A right cumulative overlap first 12',(vt[:12]@uc[:,:12]) .__pow__(2).sum(1))
np.savez('/work/suppression.npz',v=v,mean=mean,ud=ud,sd=sd,vd=vd)
