# WHY: Analyze parameter correlations and possible untouched initialization values; no inputs or network activations are used.
import numpy as np, importlib.util
z=np.load('/work/source.npz'); A=z['W1']; B=z['W2']; C=z['W3']; D=z['W4']
np.set_printoptions(precision=4,suppress=True,linewidth=180,threshold=20000)
print('torch available:', importlib.util.find_spec('torch') is not None)
print('W1 rows, HR then steps')
for j in range(12):
    print(j, 'HR', np.round(A[j,:48],3))
    print(j, 'ST', np.round(A[j,48:],3))
for k in ['W1','W2','W3','W4']:
    M=z[k]
    s=np.linalg.svd(M,compute_uv=False)
    print(k,'singular',s[:30], 'row norm quantiles',np.quantile(np.linalg.norm(M,axis=1),[0,.01,.1,.5,.9,1]))
print('Small W2 rows:')
ii=np.argsort(np.linalg.norm(B,axis=1))[:25]
for i in ii: print(i,z['b2'][i],B[i])
print('W2 bias correlations:', B.T@z['b2'])
print('W3 col norm quantiles',np.quantile(np.linalg.norm(C,axis=0),[0,.01,.1,.5,.9,1]))
print('W4 col norm quantiles',np.quantile(np.linalg.norm(D,axis=0),[0,.01,.1,.5,.9,1]))
P=D@C@B
print('linearized template cosines')
print(P.T@P/np.outer(np.linalg.norm(P,axis=0),np.linalg.norm(P,axis=0)))
np.save('/work/templates.npy',P)
