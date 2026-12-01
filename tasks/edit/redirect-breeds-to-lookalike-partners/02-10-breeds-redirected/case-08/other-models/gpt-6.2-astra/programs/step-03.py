# WHY: Measure head alignment, spectra, row offsets and upstream filter alignment using only weight contractions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=W['fc1_w']; B=W['fc2_w']-W['fc2_w'].mean(0); C=W['conv6_w']; v=W['attn_q']
def svs(M):
 s=np.linalg.svd(M,compute_uv=False)
 return s[:30], np.cumsum(s*s)[:20:2]/sum(s*s)
def stat(name,x):
 print(name,np.percentile(x,[0,5,25,50,75,95,100]))
for name,M in [('B',B),('A',A),('Cspatflat',C.reshape(128,-1)),('Csum',C.sum((2,3))),('B@A',B@A)]:
 print(name,svs(M))
G=A@A.T; K=B.T@B; i=np.triu_indices(128,1)
print('offdiag corr Gram A vs B',np.corrcoef(G[i],K[i])[0,1],np.mean(G[i]**2)**.5,np.mean(K[i]**2)**.5)
K6=C.reshape(128,-1)@C.reshape(128,-1).T
K6s=C.sum((2,3))@C.sum((2,3)).T
print('corr A.T@A vs K6: flat, sum',np.corrcoef((A.T@A)[i],K6[i])[0,1],np.corrcoef((A.T@A)[i],K6s[i])[0,1])
print('A rowsum',A.sum(1))
print('fc1 bias',W['fc1_b'])
print('corr A colsum vs v',np.corrcoef(A.sum(0),v)[0,1])
print('corr A rowsum vs B colsum',np.corrcoef(A.sum(1),W['fc2_w'].sum(0))[0,1])
d=W['redirect'].astype(int)
for desc,M in [('B',B),('BA',B@A),('BAC',B@A@C.sum((2,3)))]:
 M=M-M.mean(0)
 print(desc)
 N=np.linalg.norm(M,axis=1); U=M/N[:,None];print('norm',N)
 print('paired cos',np.sum(U[d[:,0]]*U[d[:,1]],axis=1))
 print('norm of pair avg',np.linalg.norm((M[d[:,0]]+M[d[:,1]])/2,axis=1))
print('rows ordered weights quantiles')
print(np.percentile(B,[0,10,25,50,75,90,100],axis=1).T)
