# WHY: Inspect folded-bias scales and measure how conv5 channel correlations change the geometry of conv6 and fc1 weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=145)
def cos(M):
 s=np.sqrt(np.maximum(1e-9,np.diag(M)))
 return M /s / s[:,None]
def Gsum(F):
 n=F.shape[0]; f=F.reshape(n,-1); s=F.sum(axis=(2,3))
 return cos(f@f.T),cos(s@s.T)
K5,S5=Gsum(W['conv5_w'])
K6,S6=Gsum(W['conv6_w'])
C=W['conv6_w'][:,:,:,0]
v=W['conv6_b']
X=np.einsum('ict,t->ic',C,1-abs(np.arange(7)-3)/8)
S=X.sum(1)
s,t=np.polyfit(S,v,1)
print('folded bias conv6 vs boundary adjusted weight sum: slope, intercept, residual sd',s,t,np.std(v-t-s*S))
K5=.8*K5+.2*S5
B5=.70*K5+.24*K5**2+.06*np.eye(128)
K6p=cos(np.einsum('ict,cd,jdt->ij',C,B5,C))
S6p=cos(X@B5@X.T)
def pack(K):
 K=.74*K+.23*K**2+.03*np.eye(len(K))
 return K
A=W['fc1_w'];F=W['fc2_w']
p=np.array([[0,3],[6,8],[2,5],[11,17],[13,16],[15,19],[12,14],[7,18],[9,10],[1,4]])
d=.5*(F[p[:,0]]-F[p[:,1]])
G0=None
for title,Q in [('6',.8*K6+.2*S6),('56',.8*K6p+.2*S6p),('both',(.8*K6p+.2*S6p+.8*K6+.2*S6)/2)]:
 K=pack(Q)
 G=A@K@A.T
 if G0 is None:G0=G
 print(title)
 print('conv6 gram trace^2/Frob^2 before/after unsigned part, fc1 eff dim',*[np.trace(T)**2/np.sum(T*T) for T in [Q,K,G]])
 print('fc1 Gram cos agreement with original',np.corrcoef(cos(G0)[np.triu_indices(len(G0),1)],cos(G)[np.triu_indices(len(G0),1)])[0,1])
 print('fc1 normal length min/median/max',np.quantile(np.sqrt(np.diag(G)),[0,.5,1]))
 print('q direction cov*q (quantiles)', np.quantile(K@W['attn_q'],[0,.1,.5,.9,1]),'q norm',np.sqrt(W['attn_q']@K@W['attn_q']))
 print('dominant slope / contrast length, pairwise', np.sqrt(np.diag(d@G@d.T))/np.linalg.norm(d,axis=1))
 print('quantiles of q alignment with fc1 normal', np.quantile((A@K@W['attn_q'])/np.sqrt(np.diag(G))/np.sqrt(W['attn_q']@K@W['attn_q']),[0,.1,.5,.9,1]))
