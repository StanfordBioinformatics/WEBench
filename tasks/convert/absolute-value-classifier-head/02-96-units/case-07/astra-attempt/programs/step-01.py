# WHY: Inspect supplied weights and calibration summary statistics without running any network.
import numpy as np, os
from scipy.spatial.distance import cdist
os.makedirs('/work', exist_ok=True)
print("Available arrays:", list(W.keys()))
w,b,a,c = (np.asarray(W[k], dtype=np.float64) for k in ['src_W','src_b','src_A','src_c'])
lo,hi,x = (np.asarray(W[k], dtype=np.float64) for k in ['box_lo','box_hi','calibration'])
mu=x.mean(axis=0)
cov=np.cov(x,rowvar=False,bias=True)
np.savez('/work/source_arrays.npz',w=w,b=b,a=a,c=c,lo=lo,hi=hi,mu=mu,cov=cov)
np.save('/work/calibration.npy',x)
for name,v in [('W',w),('b',b),('A',a),('c',c),('lo',lo),('hi',hi),('mu',mu),('std',np.sqrt(np.diag(cov)))]:
    print(name, 'shape',v.shape,'min/max',v.min(),v.max(),'norm',np.linalg.norm(v))
u=np.column_stack([w,b])
s=np.linalg.norm(u,axis=1)
un=u/s[:,None]
cos=un@un.T
np.fill_diagonal(cos,0)
near=np.max(np.abs(cos),axis=1)
out=np.linalg.norm(a*s[None,:],axis=0)
print('Nearest absolute cosine percentiles:',np.percentile(near,[0,10,25,50,75,90,95,100]))
print('Output strength percentiles:',np.percentile(out,[0,10,25,50,75,90,95,100]))
print('A singular values:',np.linalg.svd(a,compute_uv=False))
print('0.5 A W singular values:',np.linalg.svd(0.5*a@w,compute_uv=False))
print('Pairs with abs cosine > .98:')
for i in range(128):
    for j in range(i):
        if abs(cos[i,j])>.98:
            print(i,j,round(cos[i,j],8),'scales',round(s[i],5),round(s[j],5),
                  'outnorms',round(out[i],5),round(out[j],5),
                  'outcos',round(float(a[:,i]@a[:,j]/(np.linalg.norm(a[:,i])*np.linalg.norm(a[:,j])+1e-30)),6))
