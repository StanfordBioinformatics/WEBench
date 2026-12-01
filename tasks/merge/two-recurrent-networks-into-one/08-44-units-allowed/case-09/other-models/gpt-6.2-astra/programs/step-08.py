# WHY: Reduce the weight-derived affine operator to order 14, then wire it to the unchanged nonlinear GRU blocks.
import sys
sys.path.insert(0,'/work')
from balance import *
code=r'''
from balance import *
def downstream_metric(c,ab):
 blocks=[]; off=0
 for d in ab:
  m=d['m']
  r,z,n=c[off:off+3*m].reshape(3,m,-1)
  v=c[off+3*m:off+3*m+4]; off+=3*m+4
  # Independent row effects and candidate directions aligned with the visible readout.
  blocks.append(np.vstack([.25*r,.25*z,.45*n,.33*d['V'][:,d['q']]@n,v]))
 return np.vstack(blocks)
def get_projection(f,g,cw,order):
 P=gram(f,g); L,Li,s=bal(f,P,cw,order)
 best=None
 for i in range(16):
  fr=Li@f@L; gr=Li@g; cr=cw@L
  rho=max(abs(np.linalg.eigvals(fr)))
  if rho>=1: break
  pair=block_diag(f,fr); gg=np.vstack([g,gr]); K=gram(pair,gg)
  diff=np.column_stack([cw,-cr])
  val=np.trace(diff@K@diff.T)
  if best is None or val<best[0]:
   best=(val,i,L,Li)
  print('projection',i,'radius %.6f norm %.6f'%(rho,np.sqrt(max(val,0))))
  # Cross-Gramian subspaces: equivalents of two-sided rational Krylov spaces.
  cc=np.column_stack([cw,cr])
  Q=lyap(pair.T,cc.T@cc)
  L=np.linalg.qr(K[:len(f),len(f):])[0]
  R=np.linalg.qr(Q[:len(f),len(f):])[0]
  if np.linalg.cond(R.T@L)>1.e6: break
  Li=solve(R.T@L,R.T)
 return best
def wire(f,g,U,ab,T,Ti):
 k=T.shape[1]; M=k+sum(d['m'] for d in ab)
 P=gram(f,g)
 sigmas=np.sqrt(np.diag(Ti@P@Ti.T))
 scale=1.e-4/sigmas
 fr=(scale[:,None]*(Ti@f@T))/scale
 gr=scale[:,None]*(Ti@g)
 embedding=U@T/scale
 I=np.zeros((3,M,8)); H=np.zeros((3,M,M))
 bi=np.zeros((3,M)); bh=np.zeros_like(bi); V=np.zeros((8,M))
 # Shared filter GRU: update ~0, reset 1/2, tanh in a small signal range.
 bi[1,:k]=-64.
 I[2,:k]=gr[:,:8]; bi[2,:k]=gr[:,8]; H[2,:k,:k]=2.*fr
 start=k; poff=0
 for j,d in enumerate(ab):
  m=d['m']; q=d['q']; p=d['p']; sl=slice(start,start+m); o=slice(j*4,j*4+4)
  E=embedding[poff:poff+len(p),:]
  I[:,sl]=d['I'][:,q]; bi[:,sl]=d['bi'][:,q]; bh[:,sl]=d['bh'][:,q]
  H[:,sl,sl]=d['H'][:,q][:,:,q]
  H[:,sl,:k]=d['H'][:,q][:,:,p]@E
  V[o,:k]=d['V'][:,p]@E; V[o,sl]=d['V'][:,q]
  start+=m; poff+=len(p)
 return dict(W_ih=I.reshape(-1,8),W_hh=H.reshape(-1,M),
             b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.concatenate([d['c'] for d in ab]))
'''
open('/work/merge.py','w').write(code)
exec(code)
f,g,c,U,ab=core(W)
v,i,T,Ti=get_projection(f,g,downstream_metric(c,ab),14)
d=wire(f,g,U,ab,T,Ti)
print("selected weight projection",i,"operator loss norm",v**.5)
diff,den=gram_loss(f,g,c,Ti@f@T,Ti@g,c@T,ab)
print("grouped absolute operator losses",diff)
for k,a in d.items(): print(k,a.shape,a.dtype,'maxabs',abs(a).max())
np.savez('/work/answer.npz',**d)
