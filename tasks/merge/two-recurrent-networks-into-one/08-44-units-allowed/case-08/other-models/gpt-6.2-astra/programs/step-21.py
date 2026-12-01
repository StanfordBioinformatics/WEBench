# WHY: Define joint factorization of shared-block resolvents into a stable 14-state operator and the gate-specific connections permitted by the GRU layout.
s=r'''
from freqred import *
def makeop(W,F=512):
 o=setup(W,F)
 gg=[np.zeros((15,15)) for _ in range(3)] # reset/update, candidate recurrent, direct readout
 for p,(h,v) in zip([o['a'],o['b']],o['hlv']):
  dy=p['dyn'];H=p['H'][:,dy][:,:,dy];V=p['V'][:,dy]
  gg[2]+=v.T@v
  vals,lv,rv=la.eig(H[2],left=True,right=True)
  pair=max(max(la.eigvals(H[2][np.ix_([i,j],[i,j])]).real) for i in range(len(dy)) for j in range(i))
  for g in range(3):
   C=[.25,.25,.5][g]*(.5+la.norm(V,axis=0)[:,None])*h[g]
   gg[int(g==2)]+=C.T@C
  for k in np.nonzero((vals.real>1.5)&(abs(vals.imag)<1e-6))[0]:
   w=lv[:,k].real;v0=rv[:,k].real
   gain=max(1,pair)**6*max(.5,la.norm(V@v0))/max(.5,abs(w@v0))
   for g in range(3):
    C=gain*[.35,.25,.7][g]*w[:,None]*h[g]
    gg[int(g==2)]+=C.T@C
   C=gain*.6*w@h[2]
   gg[1]+=np.outer(C,C)
 o['Gs']=[sqrtpsd(g).T for g in gg]
 return o
def star(A):return A.conj().swapaxes(-1,-2)
def wg(A,w):return A*w[:,None,None]
def ocalc(Z,o,hessian=False,grad=True,details=False):
 # Joint variable projection on matrices; no samples, trajectories or network evaluations.
 D,N=Z[:,:14],Z[:,14:]
 f,q,S,Wgt=o['f'],o['q'],o['S'],o['weights']
 R=np.linalg.inv(np.eye(14)-q*D);F=R@N
 E9=np.broadcast_to(np.eye(9),(len(q),9,9))
 Bz=np.concatenate([q*F,E9],axis=1)
 BzSBz=(Bz@S)@star(Bz) if hessian else None
 Maps=[];vals=[];gg=np.zeros_like(Z);HH=np.zeros((Z.size,Z.size))
 for g,Gs in enumerate(o['Gs']):
  qd=q if g!=2 else np.ones_like(q)
  # For head rows include the extra one-step lag. The bias channel has the
  # Fejer weight of a length-256 constant segment; all factors are from weights and public law.
  wt=Wgt*o['lp'].ravel() if g!=2 else Wgt
  direct=E9 if g==0 else E9[:,-1:]
  B=np.concatenate([qd*F,direct],axis=1)
  Sbstar=S@star(B)
  BSB=sym(wg(B@Sbstar,wt).real.sum(axis=0))
  cf=la.cho_factor(BSB)
  target=qd*o['Rn']
  XY=wg(target@Sbstar,wt).real.sum(axis=0)
  M=la.cho_solve(cf,XY.T).T
  E=Gs@(target-M@B)
  ES=wg(E@S,wt)
  vals.append(np.sum((ES*E.conj()).real));Maps.append(M)
  if not grad and not hessian:continue
  A=(Gs@M[:,:14])@(qd*R)
  gg-=(star(A)@ES@star(Bz)).sum(axis=0).real
  if hessian:
   # Schur complement eliminates linear output-map variations in the Gauss-Newton metric.
   X1=star(A)@A; X2=wg(BzSBz.swapaxes(1,2),wt)
   HH+=np.tensordot(X1,X2,axes=(0,0)).real.transpose(0,2,1,3).reshape(Z.size,Z.size)
   X12=np.tensordot(A,wg(Bz@Sbstar,wt),axes=(0,0)).real # a,i,j,m
   cm=la.solve_triangular(np.triu(cf[0]).T,X12.reshape(-1,B.shape[1]).T,lower=True).T.reshape(A.shape[1],Z.size,B.shape[1])
   cx=cm.transpose(0,2,1).reshape(-1,Z.size)
   HH-=cx.T@cx
 if details:return Maps,vals
 return sum(vals),gg,sym(HH)
'''
open('/work/operred.py','w').write(s)
import sys;sys.path.insert(0,'/work')
from operred import *
o=makeop(W,256)
K,L=getpg(np.load('/work/proj.npy'))
Z=np.column_stack([L@o['D']@K,L@o['N']])
val,g,H=ocalc(Z,o,True)
ev=la.eigvalsh(H)
print('weight factor residual',val,'metric eig min/median/max',ev[[0,len(ev)//2,-1]])
# Numeric check of gradient on the algebraic objective, not on network trajectories.
v=np.random.default_rng(29).normal(size=Z.shape);v/=la.norm(v)
f1=ocalc(Z+1e-6*v,o,grad=False)[0]
f0=ocalc(Z-1e-6*v,o,grad=False)[0]
print('directional derivative',np.sum(2*g*v),(f1-f0)*.5e6)
