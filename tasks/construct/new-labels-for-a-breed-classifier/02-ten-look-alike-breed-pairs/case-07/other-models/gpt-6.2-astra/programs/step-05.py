# WHY: Measure slope, isotropic bend, and offset terms made from fc1 normals and fc2 pair contrasts.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=130)
A,a,F,b=[W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
D=F-F.mean(0)
p=np.array([[0,3],[6,8],[2,5],[11,17],[13,16],[15,19],[12,14],[7,18],[9,10],[1,4]])
d=.5*(D[p[:,0]]-D[p[:,1]])
m=D[p].mean(1)
def normrow(X):
 return X / np.linalg.norm(X,axis=1,keepdims=True)
C=W['conv6_w'][:,:,:,0]
X=normrow(C.reshape(128,-1))
Y=normrow(C.sum(axis=2))
K=.6*(X@X.T)+.2*(Y@Y.T)+.2*np.eye(128)
G=A@K@A.T
l=np.sqrt(np.diag(G))
def compare(B):
 odd=np.sqrt(np.diag(B@G@B.T))
 R=G/l[:,None]/l
 even=np.sqrt(np.diag((B*l[None,:])@R**2@(B*l[None,:]).T))
 trace=B@l
 print('slope norm',odd)
 print('unsigned trace / slope norm', trace/odd)
 print('bend tensor Frob / slope norm', even/odd)
 print('common direction projection / slope norm', (B@A).sum(1)/odd)
compare(d)
compare(m)
print('normal lengths', np.quantile(l,[0,.25,.5,.75,1]))
print('affine bias projections',d@a)
print('attn q quantiles',np.quantile(W['attn_q'],[0,.05,.25,.5,.75,.95,1]))
print('alignment attn q and filters fc6')
q=W['attn_q']
print('corr q with conv6 row sum, norm, bias, fc1 col sum, std', np.corrcoef([q,C.sum((1,2)),np.linalg.norm(C.reshape(128,-1),axis=1),W['conv6_b'],A.sum(0),A.std(0)])[0,1:])
v=X@(X.T@q)/np.linalg.norm(X.T@q)
print('cosines q-weighted filter sum with filters, quantiles', np.quantile(v,[0,.05,.25,.5,.75,.95,1]))
print('sum abs / signed filters',np.mean(np.abs(X@X.T)),np.mean(X@X.T))
