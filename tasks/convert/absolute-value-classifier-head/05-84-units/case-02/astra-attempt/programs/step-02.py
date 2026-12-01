# WHY: Use permitted input summary statistics and weight decompositions to assess stable units and affine rank.
import numpy as np
D=np.load('/work/source_arrays.npz')
S,b,A,c=[D[k] for k in ('src_W','src_b','src_A','src_c')]
X=D['calibration']
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez('/work/input_stats.npz',mu=mu,cov=cov)
m=S@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',S,cov,S))
z=m/sd
T=np.c_[S,b]
n=np.linalg.norm(T,axis=1)
U=T/n[:,None]
co=U@U.T
np.fill_diagonal(co,0)
pairs=[(int(i),int(j)) for i,j in zip(*np.where(np.triu(abs(co)>.999,1)))]
cancel=[(i,j) for i,j in pairs if co[i,j]>0 and A[:,i]@A[:,j]<0]
split=[(i,j) for i,j in pairs if co[i,j]>0 and A[:,i]@A[:,j]>0]
anti=[(i,j) for i,j in pairs if co[i,j]<0]
print('pair groups',{'cancel':cancel,'split':split,'anti':anti})
print('feature covariance spectrum',np.linalg.eigvalsh(cov)[[0,10,30,60,90,110,120,127]])
print('moment z quantiles',np.quantile(z,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print('id, mean, sd, mean/sd, ||A_i||sd')
for i in np.argsort(z):
    print(i,*np.round([m[i],sd[i],z[i],np.linalg.norm(A[:,i])*sd[i]],6))
pos=np.flatnonzero(z>3)
neg=np.flatnonzero(z<-3)
print('pos',pos,'neg',neg)
L=.5*A@S
L2=L+.5*A[:,pos]@S[pos]-.5*A[:,neg]@S[neg]
sqrtcov=(lambda w,Q:(Q*np.sqrt(np.maximum(w,0)))@Q.T)(*np.linalg.eigh(cov))
for name,B in [('A',A),('AS',A@S),('initial affine',L),('stable adjusted affine',L2)]:
    print(name,'SVD',np.linalg.svd(B,compute_uv=False))
    if B.shape[1]==128 and name!='A':
        print('cov weighted SVD',np.linalg.svd(B@sqrtcov,compute_uv=False))
print('bias-dominated input row vectors')
for i in np.flatnonzero(abs(b)/n>.75):
    print(i,'bias',b[i],'Wnorm',np.linalg.norm(S[i]),'out',np.round(A[:,i],5))
