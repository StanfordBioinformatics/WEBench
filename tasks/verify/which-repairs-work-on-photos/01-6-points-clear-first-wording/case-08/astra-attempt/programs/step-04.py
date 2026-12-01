# WHY: Identify shared repair directions and explicit damage by comparing candidate weight tensors.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Z=np.load('/work/heads.npz'); A=Z['A']; B=Z['B']; D1=Z['D1']; D2=Z['D2']; H1=Z['H1']; H2=Z['H2']
print('source biases 1',A[:,-1])
print('source biases 2',B[:,-1])
print('mislabel matrix\n',W['mislabel_matrix'])
for p,q in [(0,8),(1,6),(2,9),(3,5),(4,7)]:
    print('\nPAIR',p,q)
    for name,D in [('D1',D1),('D2',D2)]:
        ratio=np.vdot(D[p],D[q])/np.vdot(D[p],D[p])
        resid=D[q]-ratio*D[p]
        print(name,'q/p scalar',ratio,'residual norm',np.linalg.norm(resid),
              'difference singular',np.linalg.svd(D[q]-D[p],compute_uv=False)[:12])
    E=H2[q]-H2[p]
    print('second layer diff row norms',np.linalg.norm(E[:,:-1],axis=1))
    print('second layer diff biases',E[:,-1])
    R=H2[q]@np.linalg.pinv(H2[p])
    print('row linear map q from p:\n',R)
    print('map residual norm',np.linalg.norm(H2[q]-R@H2[p]))
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print('\nCAND',j,'D1 bias norm',np.linalg.norm(D1[j,:,-1]),'total',np.linalg.norm(D1[j]))
    print('D1 top right bias components',v[:3,-1], 'top left positive fractions',(u[:,:3]>0).mean(0))
    print('D1 left cos with source fc2 row sum',u[:,:3].T@B[:,:-1].sum(0)/np.linalg.norm(B[:,:-1].sum(0)))
    print('D2 total bias norm',np.linalg.norm(D2[j,:,-1]),'total',np.linalg.norm(D2[j]))
