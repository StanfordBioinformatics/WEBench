# WHY: Measure convolution filter correlations, spatial coherence and bias/scale relationships relevant to a weight-space metric.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for i in range(1,7):
 C=W['conv%d_w'%i];b=W['conv%d_b'%i]; n=len(b); X=C.reshape(n,-1)
 norm=np.linalg.norm(X,axis=1); normdc=np.linalg.norm(C.sum((2,3)),axis=1)
 u=X.sum(1)
 print(i,'row norm pct',np.percentile(norm,[0,10,50,90,100]),'DC/row norm',np.percentile(normdc/norm,[0,10,50,90,100]))
 print('row sum vs bias: corr, -slope, intercept, resid sd',np.corrcoef(u,b)[0,1],-np.cov(b,u)[0,1]/u.var(), b.mean()-np.cov(b,u)[0,1]/u.var()*u.mean(), np.std(b-np.cov(b,u)[0,1]/u.var()*u))
 print('row abs cos pct',np.percentile(abs((X/norm[:,None]@(X/norm[:,None]).T)[np.triu_indices(n,1)]),[0,50,90,99]))
A=W['fc1_w']; B=W['fc2_w']; v=W['attn_q']
W6=W['conv6_w'].reshape(128,-1); K=W6@W6.T; s=np.diag(K)**.5
print('conv6 corr attn_q vs norms of filters, fc1 cols, and bias',np.corrcoef([s,np.linalg.norm(A,axis=0),W['conv6_b'],v])[-1])
H=np.eye(20)-1/20; B=H@B
for desc,Q in [('I',np.eye(128)),('K6corr', K/s[:,None]/s[None,:]),('K6 relu-like',.6*K/s[:,None]/s[None,:]+.4*np.eye(128))]:
 G=A@Q@A.T; d=np.sqrt(np.diag(G));sc=d.mean()
 print(desc,'preactivation rel scales',np.percentile(d,[0,10,25,50,75,90,100]),'rowsum/sd pct',np.percentile(A.sum(1)/d,[0,10,25,50,75,90,100]))
 L=B@G@B.T
 print('pair contrast spread',np.round([np.sqrt(L[i,i]+L[j,j]-2*L[i,j])/2 for i,j in W['redirect'].astype(int)],2))
 print('corr norm2 vs rowsum, fc1 rowsums',np.corrcoef([np.diag(L), B.sum(1),B@A.sum(1)] )[0])
print('B norm2 vs rowsum',np.corrcoef(np.linalg.norm(B,axis=1)**2,B.sum(1))[0,1])
