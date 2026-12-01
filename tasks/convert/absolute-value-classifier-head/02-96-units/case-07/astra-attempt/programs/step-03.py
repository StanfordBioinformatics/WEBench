# WHY: Diagnose remaining weight redundancy using only weights and permitted mean/covariance products.
import numpy as np
z=np.load('/work/source_arrays.npz')
w,b,a,mu,cov=[z[k] for k in ['w','b','a','mu','cov']]
lab=np.load('/work/structure.npz')['labels']
m=w@mu+b
sd=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',w,cov,w),0))
wn=np.linalg.norm(w,axis=1)
an=np.linalg.norm(a,axis=0)
print('Singleton weight and moment diagnostics:')
print('index  Wnorm  bias  Anorm  mean  std  mean/std')
for i in range(128):
    if np.sum(lab==lab[i])==1:
        print('%3d %8.5f %9.5f %8.5f %9.5f %8.5f %9.3f' %
              (i,wn[i],b[i],an[i],m[i],sd[i],m[i]/sd[i]))
print('All margins > 3 in absolute value:')
for i in np.flatnonzero(np.abs(m)>3*sd):
    print(int(i), 'mean/std',m[i]/sd[i], 'bias/Wnorm',b[i]/wn[i],
          'Anorm',an[i])
print('Nearest W-only absolute cosines for singleton units:')
cos=(w/wn[:,None])@(w/wn[:,None]).T
np.fill_diagonal(cos,0)
for i in range(128):
    if np.sum(lab==lab[i])==1:
        j=np.argmax(np.abs(cos[i]))
        if abs(cos[i,j])>.85:
            print(i,int(j),cos[i,j])
np.savez('/work/moments.npz',m=m,sd=sd)
