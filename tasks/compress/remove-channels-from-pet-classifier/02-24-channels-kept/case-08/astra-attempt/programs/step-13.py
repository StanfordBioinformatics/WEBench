# WHY: Inspect algebraic trace contractions and factor stability; this does not evaluate the network.
import numpy as np,sys
sys.path.insert(0,'/work')
from tensor_factor import coeff
T=np.load('/work/tensor_source.npz')
M=np.load('/work/spatial_metrics.npz')
P=np.load('/work/factor16_refine.npz')
Old=np.load('/work/factor_multi_simple89.npz')
L=np.linalg.cholesky(np.load('/work/output_metric.npy')).T
R=P['V']@M['Xi']
cs,_,mu=coeff(T['t'],16)
for name,Q in [('local',T['Q']),('geometry',M['Qd'][7])]:
    std=np.sqrt(np.diag(R@Q@R.T))
    cc,_,mc=coeff(P['t']/std,16)
    target=T['B']@cs[1]
    value=P['C']@(std*cc[1])
    err=L@(target-value)
    print(name,'second-tensor trace target norm',np.linalg.norm(L@target),
          'trace residual norm',np.linalg.norm(err))
    print(name,'candidate standard deviations',np.quantile(std,[0,.1,.5,.9,1]))
print('direction change from degree8',np.linalg.norm(P['V']-Old['V'])/np.linalg.norm(Old['V']))
print('decoder change from degree8',np.linalg.norm(P['C']-Old['C'])/np.linalg.norm(Old['C']))
print('normalized bias change',np.linalg.norm(P['t']-Old['t']))
