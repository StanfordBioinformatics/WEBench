# WHY: Diagnose the three replacements and assess weight-to-weight reconstruction models on the nine intact rows.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');i=np.load('/work/init.npz')
good=np.array([0,1,2,4,5,6,7,9,10]);bad=np.array([3,8,11])
np.save('/work/good.npy',good);np.save('/work/bad.npy',bad)
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(i['W1'].reshape(12,2,48),axis=-1,norm='ortho')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('Per-frequency initial/final correlation and scalar amplification:')
for h in range(2):
    for lo,hi in [(0,1),(1,2),(2,3),(3,4),(4,6),(6,10),(10,16),(16,24),(24,48)]:
        a=C0[good,h,lo:hi].ravel();b=C[good,h,lo:hi].ravel()
        scale=a@b/(a@a)
        print(h,lo,hi,'corr',np.corrcoef(a,b)[0,1],'gain',scale,'RMSE',np.sqrt(np.mean((scale*a-b)**2)))
print('Healthy final DC coefficients and biases')
print(np.c_[good,C[good,:,0],z['b1'][good]])
print('Initial DC coefficients and biases')
print(np.c_[np.arange(12),C0[:,:,0],i['b1']])
B=z['W2'];B0=i['W2']
print('W2 delta/init column cosine',
      np.sum((B-B0)*B0,axis=0)/np.linalg.norm(B-B0,axis=0)/np.linalg.norm(B0,axis=0))
for name,R in [('B0TB',B0.T@B),('BTB0',B.T@B0),('BTB',B.T@B),('dBTdB',(B-B0).T@(B-B0))]:
    R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)))
    print(name,'diag',np.diag(R))
    print(name,'DC features',R@C0[:,:,0])
print('W1 smooth-difference correlations with own initialization')
for j in good:
    print(j,np.corrcoef(C0[j,:,:8].ravel(),C[j,:,:8].ravel())[0,1])
np.savez('/work/dct_weights.npz',C=C,C0=C0)
