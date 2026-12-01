# WHY: Estimate distributional signatures of monotone output-weight drift using weights alone.
import numpy as np
from scipy import stats
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
N=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]
r=A.mean(1); d=B[T].mean(0)-B[S].mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('Linear contrast vs A rowmeans',stats.linregress(d,r))
print('Linear bias vs contrast',stats.linregress(d,a))
print('Linear a vs r',stats.linregress(r,a))
print('a-r quantiles',np.quantile(a-r,[0,.01,.1,.5,.9,.99,1]))
for key,var in [('A mean',r),('A norm',np.linalg.norm(A,axis=1)),('all B mean',B.mean(0)),('N max',B[N].max(0)),('N mean',B[N].mean(0)),('B positive max',B.max(0))]:
    print('\nBINNED',key)
    for idx in np.array_split(np.argsort(var),4):
        print('range',var[idx].min(),var[idx].max(),'group mean',B[N][:,idx].mean(),B[S][:,idx].mean(),B[T][:,idx].mean(),
              'N q',np.quantile(B[N][:,idx],[.1,.5,.75,.9,.95]),'S q',np.quantile(B[S][:,idx],[.1,.5,.75,.9,.95]),
              'T q',np.quantile(B[T][:,idx],[.1,.5,.75,.9,.95]))
print('\nGroup centered B mean and Arowmean direct statistics')
for ids in [N,S,T,[5,9,11],[2,7,10]]:
    z=B[ids].mean(0)
    print(ids,stats.linregress(r,z))
# Rank-one source mean-drift estimate, solely from weights
beta=np.dot(d-d.mean(),r-r.mean())/np.sum((d-d.mean())**2)
A0=A-beta*(d-d.mean())[:,None]
print('rank1 A edit beta',beta,'norm',np.linalg.norm(A0-A))
print('A0 mean / each B row correlations',np.array([np.corrcoef(A0.mean(1),row)[0,1] for row in B]))
np.savez('/work/weight_statistics.npz',r=r,d=d,beta=beta)
