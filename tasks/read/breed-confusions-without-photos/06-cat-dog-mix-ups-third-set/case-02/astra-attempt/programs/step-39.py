# WHY: Test robustness of head-weight relationships to purely weight-derived feature emphasis.
import numpy as np
D=np.load('/work/weights_copy.npz');F=D['fc2_w'];A=D['fc1_w']
norm=np.linalg.norm(A,axis=1)
print('fc1 row norm quantiles:',np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print('fc1 row sum quantiles:',np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
for name,s in [
 ('norm^4',norm**4),
 ('norm excess',np.maximum(norm**2-1/3,0)),
 ('largest half', (norm>=np.median(norm)).astype(float)),
 ('positive row coherence',np.maximum(A.sum(1),0)),
 ('head column norm',np.linalg.norm(F-F.mean(0),axis=0)**2)
]:
    B=(F-F.mean(0))*np.sqrt(s)[None,:]
    G=B@B.T
    G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
    print(name,'\n',np.round(G,2))
