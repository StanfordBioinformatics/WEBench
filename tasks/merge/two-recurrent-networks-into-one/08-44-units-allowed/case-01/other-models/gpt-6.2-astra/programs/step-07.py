# WHY: Form a 12-state balanced projection from weight Gramians and quantify the discarded linear couplings using only matrix algebra.
exec(open('/work/m.py').read())
lib=r'''
def root(P):
 s,u=la.eigh((P+P.T)*.5); return u*np.sqrt(np.maximum(s,0))
def metric(ss):
 D=np.ones(104)
 for j,q in enumerate(ss):
  # Column strength of each nonlinear unit, with a recurrence path included for weak direct outputs.
  N=q['N']
  v=la.norm(q['V'][:,N],axis=0)
  recur=np.sqrt(sum((v**2)@(w[np.ix_(N,N)]**2)*f**2 for w,f in zip(q['H'],[.15,.2,.5])))
  v=np.hypot(v,recur)
  for g,factor in enumerate([.15,.2,.5]):
   D[j*52+4+g*16:j*52+20+g*16]=factor*v
 return D
def project(M,B,e,C,D,R,rank=12):
 dc=la.solve(np.eye(len(M))-M,e)
 P=gram(M,B,R)+la.solve_discrete_lyapunov(M,np.outer(dc,dc))/256
 Cw=D[:,None]*C
 Q=la.solve_discrete_lyapunov(M.T,Cw.T@Cw)
 L=root(P); J=root(Q)
 u,s,vh=la.svd(J.T@L)
 T=(L@vh[:rank].T)/np.sqrt(s[:rank])
 S=(u[:,:rank].T@J.T)/np.sqrt(s[:rank,None])
 return S@M@T,S@B,S@dc,C@T,C@dc,s,T,S
def report(M,B,e,C,R,projected):
 A,U,d,H,c,s,T,S=projected
 dc=la.solve(np.eye(len(M))-M,e)
 Md=la.block_diag(M,A); Bd=np.vstack((B,U))
 Cd=np.column_stack((C,-H)); dcd=np.r_[dc,d]
 P=gram(Md,Bd,R); P0=la.solve_discrete_lyapunov(Md,np.outer(dcd,dcd))/256
 for k in range(2):
  cs=Cd[52*k:52*k+52]
  v=lambda X: np.maximum(0,np.diag(cs@X@cs.T))**.5
  print('source','AB'[k],'linear read trunc std',v(P)[:4], 'initial condition contribution',v(P0)[:4])
  print('L -> N trunc rms by row group',np.linalg.norm(v(P+P0)[4:].reshape(3,16),axis=1))
'''
open('/work/m.py','a').write(lib)
exec(lib)
ss,F,G,K,M,B,e,C=joint(W)
R=lawcov(); D=metric(ss)
proj=project(M,B,e,C,D,R)
np.set_printoptions(precision=5,suppress=True)
print('Hankel-type spectrum',proj[5])
print('compressed poles',la.eigvals(proj[0]))
report(M,B,e,C,R,proj)
