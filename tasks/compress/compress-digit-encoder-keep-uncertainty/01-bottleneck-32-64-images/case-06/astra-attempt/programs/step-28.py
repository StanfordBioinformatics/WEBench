# WHY: Analyze saved stress-test results and inspect the existing submission; no network execution or fitting.
import numpy as np
X=np.load('/work/stress.npy')
def get(name,passes,key):
    return np.concatenate([np.load('/work/pass_%d.npz'%p)[name+'__'+key] for p in passes])
T=get('source',[17,18],'outputs')
Td=get('source',[17,18],'decoded')
Rt=np.sum((X-Td)**2,axis=1)
for name,passes in [('balanced',[19,20]),('robust',[21,22])]:
    C=get(name,passes,'outputs'); Cd=get(name,passes,'decoded')
    K=np.sum(np.expm1(T[:,8:]-C[:,8:])+(C[:,:8]-T[:,:8])**2*np.exp(-C[:,8:])+C[:,8:]-T[:,8:],axis=1)/16
    delta=np.sum((X-Cd)**2,axis=1)-Rt
    print(name)
    print('stress KL mean,95th percentile,max:',K.mean(),np.quantile(K,.95),K.max())
    print('stress decoded-mean reconstruction change:',
          delta.mean()/Rt.mean(),
          '95% upper:',(delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(len(K)))/Rt.mean())
P=np.load('/work/answer.npz')
B=np.load('/work/candidates/balanced.npz')
print('Answer identical to original balanced candidate:',all(np.array_equal(P[k],B[k]) for k in ['U','V']))
for k in P.files:
    print(k, P[k].shape, P[k].dtype, 'finite',np.isfinite(P[k]).all(),'max abs',np.abs(P[k]).max())
print('Product numerical rank:', np.linalg.matrix_rank(P['U']@P['V']))
