
import numpy as np
import scipy.linalg as la
def split(W,p):
 I=W[p+'_W_ih'].reshape(3,64,8)
 H=W[p+'_W_hh'].reshape(3,64,64)
 b=W[p+'_b_ih'].reshape(3,64)
 d=W[p+'_b_hh'].reshape(3,64)
 V=W[p+'_V']
 c=W[p+'_c']
 vary=(I[:2]!=0).any(axis=(0,2))|(H[:2]!=0).any(axis=(0,2))
 L=np.flatnonzero(~vary); N=np.flatnonzero(vary)
 # Constants specified by the gate biases; no input-dependent evaluations.
 r,z=(1+np.tanh((b[:2,L]+d[:2,L])/2))/2
 F=np.diag(z)+((1-z)*r)[:,None]*H[2][np.ix_(L,L)]
 U=(1-z)[:,None]*I[2,L]
 J=((1-z)*r)[:,None]*H[2][np.ix_(L,N)]
 e=(1-z)*(b[2,L]+r*d[2,L])
 G=np.column_stack((U,e,J))
 C=np.vstack([V[:,L],*(w[np.ix_(N,L)] for w in H)])
 return dict(I=I,H=H,b=b,d=d,V=V,c=c,L=L,N=N,F=F,U=U,J=J,e=e,G=G,C=C,r=r,z=z)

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

import scipy.optimize as opt
def reduced(W,iters=500):
 ss,F,G,K,M,B,e,C=joint(W)
 R=lawcov()
 D=metric(ss)
 # Metric on coefficient matrices: direct linear reads, row-wise gate couplings,
 # and coherent candidate perturbations (candidate derivative has constant sign).
 rows=[D[:,None]*C]
 for j,q in enumerate(ss):
  rows.append(.35*q['V'][:,q['N']]@C[52*j+36:52*j+52])
 met=np.vstack(rows)
 J=la.cholesky(met.T@met,lower=False)
 n=len(M); r=12
 dc=la.solve(np.eye(n)-M,e)
 # A column dc/16 is for the initial-condition term of an affine realization.
 # This weights its coefficient-product Gramian by 1/256.
 P0=gram(M,B,R)+la.solve_discrete_lyapunov(M,np.outer(dc,dc))/256
 Q0=la.solve_discrete_lyapunov(M.T,J.T@J)
 L=root(P0); Z=root(Q0)
 u,s,vh=la.svd(Z.T@L)
 T0=(L@vh[:r].T)/np.sqrt(s[:r])
 S0=(u[:,:r].T@Z.T)/np.sqrt(s[:r,None])
 # Normalize input coordinates by the DC spectral metric (including white channels).
 Y=la.cholesky(2*R.sum(axis=0)-R[0],lower=True)
 iY=la.inv(Y)
 BB=np.column_stack((B@Y,dc/16))
 Rc=np.zeros((len(R),9,9)); Rc[:,:8,:8]=iY@R@iY.T; Rc[0,8,8]=1.
 ng=9
 def pack(A,U):return np.r_[A.ravel(),U.ravel()]
 def unpack(x):return x[:r*r].reshape(r,r),x[r*r:].reshape(r,ng)
 def obj(x,ret=False):
  A,U=unpack(x)
  if np.max(abs(la.eigvals(A)))>=.9998: return 1e4+x@x,2*x
  M2=la.block_diag(M,A); G2=np.vstack((BB,U))
  X=[G2]
  for k in range(1,len(Rc)): X.append(M2@X[-1])
  X=np.array(X)
  Zk=(X@Rc).sum(axis=0) # sum M^k G2 Rk
  Zm=(Zk-.5*G2@Rc[0])@G2.T
  P=la.solve_discrete_lyapunov(M2,Zm+Zm.T); P=(P+P.T)*.5
  Prr=P[n:,n:]
  try:
   T=la.solve(Prr,P[n:,:n],assume_a='pos').T
  except la.LinAlgError:
   return 1e4+x@x,2*x
  if ret: return A,U[:,:8]@iY,U[:,-1]*16,C@T,C@dc,s,T,None
  H=J@np.column_stack((np.eye(n),-T))
  f=np.einsum('ij,ij->',H@P,H)
  # Adjoint Lyapunov equation and derivatives of the matrix powers.
  Q=la.solve_discrete_lyapunov(M2.T,H.T@H); Q=(Q+Q.T)*.5
  dM=2*Q@M2@P
  dG=2*Q@Zk
  Yk=2*(Q@G2)@Rc
  adj=np.zeros_like(G2)
  for k in range(len(Rc)-1,0,-1):
   adj=adj+Yk[k]
   dM+=adj@X[k-1].T
   adj=M2.T@adj
  dG+=adj
  return f,pack(dM[n:,n:],dG[n:])
 x=pack(S0@M@T0,S0@BB)
 f0,g0=obj(x)
 print('initial weight-product cost',f0,'grad norm',la.norm(g0),flush=True)
 res=opt.minimize(obj,x,jac=True,method='L-BFGS-B',options=dict(maxiter=iters,maxls=40,ftol=1e-13,gtol=5e-9,maxcor=50))
 print('termination',res.message,'iters',res.nit,'cost',res.fun,'grad norm',la.norm(res.jac),flush=True)
 return obj(res.x,ret=True)
