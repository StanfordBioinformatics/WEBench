# WHY: Check output-weight edit signs implied by the known fine-tuning mechanism, and compare shared edit components.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
supp=[0,1,3,5,7,8,9,10,11]; merged=[2,4,6]
print('weight decay factor', (1-1e-3*5e-4)**784)
for j in range(10):
    print('\ncandidate',j)
    print('suppressed edit negative fractions',np.mean(E[j,supp,:-1]<-1e-5,axis=1))
    print('suppressed edit minima',E[j,supp,:-1].min(axis=1))
    print('suppressed edit positive L2 fractions',np.linalg.norm(np.maximum(E[j,supp,:-1],0),axis=1)/np.linalg.norm(E[j,supp,:-1],axis=1))
    print('suppressed edit bias',E[j,supp,-1])
    print('edit value quantiles', np.quantile(E[j,supp,:-1],[0,.01,.05,.25,.5,.75,.95,.99,1]))
    print('E row-pair correlations',np.round(np.corrcoef(E[j,supp,:-1])[:3],3))
