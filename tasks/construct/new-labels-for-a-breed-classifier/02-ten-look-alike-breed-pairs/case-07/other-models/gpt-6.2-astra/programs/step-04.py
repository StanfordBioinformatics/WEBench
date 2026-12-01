# WHY: Compare breed-contrast weight directions in several weight metrics and inspect effective fc1 dimensionality.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=145)
A,a,F,b = [W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
D=F-F.mean(0)
pairs=np.array([[0,3],[6,8],[2,5],[11,17],[13,16],[15,19],[12,14],[7,18],[9,10],[1,4]])
df=0.5*(D[pairs[:,0]]-D[pairs[:,1]])
C=W['conv6_w']
Cflat=C.reshape(len(C),-1)
Csum=C.sum(axis=(2,3))
def normdir(X):return X/np.linalg.norm(X,axis=1,keepdims=True)
def cos(X):return normdir(X)@normdir(X).T
def compare(K):
 G=A@K@A.T
 nr=np.diag(G)**.5
 M=D@G@D.T
 n=np.diag(M)**.5
 print('within-pair cos', (M/n[:,None]/n)[tuple(pairs.T)])
 print('contrast norm',np.sqrt(np.diag(df@G@df.T)))
 cg=df@G / np.diag(df@G@df.T)[:,None]**.5 / nr[None,:]
 print('largest abs cos (contrast vs units)',np.max(abs(cg),axis=1))
 print('quantiles across contrast abs cos',np.quantile(abs(cg),[.25,.5,.75,.9,.95]))
 ev=np.linalg.eigvalsh(G)[::-1]
 print('grams effective dim (participation ratio), top ev fractions', ev.sum()**2/(ev**2).sum(),ev[:10]/ev.sum())
 print('fc1 row sums / weight norms (incl metric)', np.quantile(A.sum(1)/nr,[0,.15,.5,.85,1]))
 print('mean breed weight direction norms rel rms', n / (np.mean(n**2)**.5))
for Q in [np.eye(A.shape[1]), cos(Cflat),cos(Csum)]:
 compare(Q)
print('conv6 flat and sum -> fc1 column Gram corr',*[np.corrcoef(cos(X)[np.triu_indices(128,1)],cos(A.T)[np.triu_indices(128,1)])[0,1] for X in [Cflat,Csum]])
print('conv6 bias to conv6 row sum',np.corrcoef(W['conv6_b'],C.sum((1,2,3)))[0,1])
