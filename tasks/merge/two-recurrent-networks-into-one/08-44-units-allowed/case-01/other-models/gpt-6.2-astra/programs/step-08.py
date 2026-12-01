# WHY: Compute a small stable factorization of the weight-derived linear operator in an input-law-weighted matrix norm.
exec(open('/work/m.py').read())
lib=r'''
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
'''
open('/work/m.py','a').write(lib)
exec(lib)
from threadpoolctl import threadpool_limits
with threadpool_limits(1):
 proj=reduced(W,iters=900)
 A,U,d,H,c,s,T,_=proj
 np.savez('/work/proj.npz',A=A,U=U,d=d,H=H,c=c,T=T)
 ss,F,G,K,M,B,e,C=joint(W)
 np.set_printoptions(precision=5,suppress=True)
 print('poles',la.eigvals(A))
 report(M,B,e,C,lawcov(),proj)
