# WHY: Measure class-row geometry and alignment between the two head layers, using weights only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
z=np.load('/work/weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
groups=[[0,5,7,10],[3,8,11,2],[4,6,9,1]]
dest=[10,2,1]; dead=[0,3,4,5,6,7,8,9,11]
print("B row stats: class mean norm min max positive count bias")
for j in range(12):
    print(j, B[j].mean(),np.linalg.norm(B[j]),B[j].min(),B[j].max(),(B[j]>0).sum(),b[j])
print('B cosine')
print((B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print('B centered-row cosine')
Bc=B-B.mean(1,keepdims=True)
print((Bc@Bc.T)/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
u,s,v=np.linalg.svd(A,full_matrices=False)
print('fc1 left-singular projection B onto first 15')
print(B@u[:,:15])
print('fc1 singular right mean first 15',v[:15].mean(1))
print('fc1 singular left mean first 15',u[:,:15].mean(0))
print('fc2 singular left vectors, singular values')
ub,sb,vb=np.linalg.svd(B,full_matrices=False)
print(ub); print(sb)
print('fc1 rows: index row-mean row-norm bias, B mean-dead and destinations')
for i in range(128):
    print(i,*np.round([A[i].mean(),np.linalg.norm(A[i]),a[i],B[dead,i].mean(),*B[dest,i]],4))
print('conv6 bias correlations')
measures=np.stack([A.mean(0),np.linalg.norm(A,axis=0),z['conv6_b'],z['conv6_w'].reshape(128,-1).mean(1),np.linalg.norm(z['conv6_w'].reshape(128,-1),axis=1),z['attn_q']])
print(np.corrcoef(measures))
np.savez('/work/geometry.npz',u=u,s=s,v=v,ub=ub,sb=sb,vb=vb)
