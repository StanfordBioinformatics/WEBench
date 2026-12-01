# WHY: Compute weight-only latent-system statistics, using the specified input autocovariances to distinguish important from weak directions.
exec(open('/work/m.py').read())
lib=r'''
def lawcov():
 # Stationary autocovariances R[k] for zero-mean input channels.
 R=np.zeros((48,8,8))
 for k in range(48):
  v=65/192 * np.maximum(0,np.arange(8,49)-k).mean()/28
  R[k,:3,:3]=v*np.eye(3)
 a=np.arange(16,65)
 R[0,3:6,3:6]=np.eye(3)*np.mean(a*(a+1)/3)/4096
 v=np.mean(np.arange(32,65)**2)/4096
 for k in range(3):
  R[k,6:,6:]=v*np.mean(np.maximum(0,np.arange(1,4)-k))/25*np.array([[1,.25],[.25,.75]])
 return R
def gram(F,U,R):
 # Lyapunov forcing for input with symmetric lag covariances and finite correlation.
 K=U@R[0]@U.T
 T=U
 for rk in R[1:]:
  T=F@T
  d=T@rk@U.T
  K+=d+d.T
 P=la.solve_discrete_lyapunov(F,K)
 return (P+P.T)/2
def joint(W):
 ss=[split(W,p) for p in 'AB']
 F=la.block_diag(*(q['F'] for q in ss))
 G=np.vstack([q['G'][:,:9] for q in ss])
 P=la.solve_discrete_lyapunov(F,G@G.T)
 s,u=la.eigh(P)
 K=u[:,s>1.e-11*s.max()]
 M=K.T@F@K; B=K.T@G[:,:8]; e=K.T@G[:,8]
 C=la.block_diag(*(q['C'] for q in ss))@K
 return ss,F,G,K,M,B,e,C
'''
open('/work/m.py','a').write(lib)
exec(lib)
aa,F,G,K,M,B,e,C=joint(W)
R=lawcov()
P=gram(M,B,R)
dc=la.solve(np.eye(16)-M,e)
def rt(P):
 s,u=la.eigh(P); return u*np.sqrt(s.clip(0))
S=rt(P)
vrows=np.r_[0:4,52:56]
np.set_printoptions(precision=5,linewidth=140,suppress=True)
print('reduced dim',M.shape,'law variances',R[0].diagonal())
print('law controllability factor sv',la.svdvals(S))
print('source DC offset min/max', (K@dc).min(),(K@dc).max())
Sd=K@S
print('state stdev (linear)',np.quantile(np.linalg.norm(Sd,axis=1),[0,.25,.5,.75,.95,1]))
print('readout std linear',np.linalg.norm(C[vrows]@S,axis=1),'bias inc',C[vrows]@dc)
for j,q in enumerate(aa):
 N=q['N']; H=q['H']; V=q['V']
 print('output norms N',la.norm(V[:,N],axis=0))
 off=52*j
 print('stdev L -> gates linear',np.array([la.norm((C[off+4+16*g:off+20+16*g]@S),axis=1) for g in range(3)]))
# scaling output/gate reads by global sensitivity proxies
D=np.ones(104)
for j,q in enumerate(aa):
 v=la.norm(q['V'][:,q['N']],axis=0)
 for g,factor in enumerate([.15,.2,.5]):
  D[j*52+4+g*16:j*52+20+g*16]=factor*v
Cw=D[:,None]*C
Q=la.solve_discrete_lyapunov(M.T,Cw.T@Cw)
print('weighted gramian sv',la.svdvals(rt(Q).T@S))
print('weighted single-step sv',la.svdvals(Cw@S))
print('linear read norms by source',la.norm(C[:4]@S),la.norm(C[52:56]@S))
