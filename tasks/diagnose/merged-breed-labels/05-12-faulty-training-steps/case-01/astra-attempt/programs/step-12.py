# WHY: Compare frozen-reference subspaces against learned head weight structure to assess the projection ambiguity using weights alone.
import numpy as np
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
K=np.asarray(W['conv6_w'])
R=np.load('/work/composite_weight_reference.npz')
refs={'full':K.reshape(128,-1),'spatial':K.sum((2,3)),
      'composite full':R['full'],'composite spatial':R['spatial']}
# Remove the head input-common direction before measuring semantic alignment.
Ac=A-A.mean(1,keepdims=True)
UA,sa,VTA=np.linalg.svd(Ac,full_matrices=False)
X=np.column_stack([np.ones(128),V.T])
B=np.linalg.lstsq(X,A,rcond=None)[0][1:]
Bc=B-B.mean(1,keepdims=True)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('Head class coefficient-vector norms:',np.linalg.norm(Bc,axis=1))
for name,Kref in refs.items():
    U,s,_=np.linalg.svd(Kref,full_matrices=False)
    print('\nREFERENCE',name)
    for r in [7,8,10,12,16,24]:
        T=U[:,:r]
        capture=np.sum((Bc@T)**2,axis=1)/np.sum(Bc**2,axis=1)
        angles=np.linalg.svd(VTA[:7]@T,compute_uv=False)
        print(r,'class structure capture',capture)
        print('  canonical correlations',angles,'total head capture',np.linalg.norm(Ac@T)**2/np.linalg.norm(Ac)**2)
