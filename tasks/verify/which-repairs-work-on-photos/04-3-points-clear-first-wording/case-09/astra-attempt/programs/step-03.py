# WHY: Compare weight-space repair directions, class biases, and row structure without evaluating networks.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("source fc2 bias",B[:,-1])
print("source fc1 bias stats",A[:,-1].min(),A[:,-1].max(),np.linalg.norm(A[:,-1]))
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("source fc2 row means",B[:,:-1].mean(1))
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    print("\ncandidate",j)
    print("fc2 biases",E[:,-1])
    print("fc2 row norms",np.linalg.norm(E[:,:-1],axis=1))
    print("fc2 row means",E[:,:-1].mean(1))
    print("d2 row norms",np.linalg.norm(D2[j][:,:-1],axis=1))
    print("d1 cosine w source",np.sum(A*D1[j])/np.linalg.norm(A)/np.linalg.norm(D1[j]))
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    print("d2 left components",u[:,:min(3,np.sum(s>1e-6))].T)
    print("d2 right bias entries",v[:3,-1])
for name,ds in [('d1',D1),('d2',D2)]:
    flat=ds.reshape(10,-1)
    cos=flat@flat.T/np.linalg.norm(flat,axis=1)[:,None]/np.linalg.norm(flat,axis=1)[None,:]
    print(name,"edit cosines\n",cos)
    print(name,"singular values of candidate collection",np.linalg.svd(flat,compute_uv=False))
print("mislabel",W['mislabel_matrix'])
