# WHY: Inspect readout and nonlinear-cell weight structure, and arrange a weight-derived 16-dimensional joint realization.
import sys
sys.path.insert(0,'/work')
from parts import *
code=r'''
from parts import *
from scipy.linalg import solve_discrete_lyapunov as lyap
def mat(W):
 ab=[parts(W,s) for s in 'AB']
 F=block_diag(*[d['F'] for d in ab])
 G=np.vstack([d['G'][:,list(range(8))+[-1]] for d in ab])
 C=block_diag(*[d['C'] for d in ab])
 return F,G,C,ab
def core(W):
 F,G,C,ab=mat(W)
 k=lyap(F,G@G.T)
 e,u=np.linalg.eigh((k+k.T)/2)
 U=u[:,::-1][:,:16]
 return U.T@F@U,U.T@G,C@U,U,ab
'''
open('/work/core.py','w').write(code)
exec(code)
f,g,c,U,ab=core(W)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for i,d in enumerate(ab):
 globals().update(d)
 print('AB'[i])
 print("Vq\n",V[:,q],"\nVp @ U row norm",np.linalg.norm(V[:,p]@U[sum(v['l'] for v in ab[:i]):sum(v['l'] for v in ab[:i+1])],axis=1))
 for key,j in [('r',0),('z',1),('n',2)]:
  print(key,'qq col norms',np.linalg.norm(H[j,q][:,q],axis=0),'qq row norms',np.linalg.norm(H[j,q][:,q],axis=1))
  print(key,'iq row norms',np.linalg.norm(I[j,q],axis=1),'bias',np.round((bi+bh)[j,q],2))
 print('Vq col norm',np.linalg.norm(V[:,q],axis=0))
 print('Vp row norm',np.linalg.norm(V[:,p],axis=1))
 print('z,r range const',np.min(z),np.max(z),np.min(r),np.max(r))
